"""CPU regression for the install / fallback logic of scripts/diagnose/h3_attn_layout.py."""
import os

import pytest

from scripts.diagnose import h3_attn_layout as al


class _Stub:
    softmax_scale = 128 ** -0.5

    def _resolve_packed_seq_npu(self, query, key, extra):
        return [query.shape[1]] * 2, [key.shape[1]] * 2


@pytest.fixture()
def impl():
    from vllm_omni.diffusion.attention.backends import flash_attn as module

    cls = module.FlashAttentionImpl
    real = cls.__dict__["_forward_prefix_kv_slice_npu"]
    yield cls
    cls._forward_prefix_kv_slice_npu = real


class _NoPacked:
    softmax_scale = 128 ** -0.5

    def _resolve_packed_seq_npu(self, query, key, extra):
        return None


def test_pad256_and_decline_reasons():
    assert al._pad256(1) == 256 and al._pad256(256) == 256 and al._pad256(16504) == 16640
    import torch

    stub, extra = _Stub(), {"laser_input_scale": 256.0}
    bf16 = torch.zeros(1, 300, 8, 128, dtype=torch.bfloat16)
    cases = {  # reason -> (backend, q, k, v, extra); every entry is outside the contract
        "dim": (stub, bf16[0], bf16[0], bf16[0], extra),
        "batch": (stub, *(torch.zeros(2, 300, 8, 128, dtype=torch.bfloat16),) * 3, extra),
        "heads": (stub, bf16, bf16[:, :, :4], bf16[:, :, :4], extra),
        "head_dim": (stub, *(bf16[..., :64],) * 3, extra),
        "dtype": (stub, *(bf16.float(),) * 3, extra),
        "scale": (stub, *(bf16,) * 3, {"laser_input_scale": 250.0}),
        "packed_contract": (_NoPacked(), *(bf16,) * 3, extra),
    }
    for reason, (backend, q, k, v, extra) in cases.items():
        assert al._fast_path(backend, q, k, v, extra, backend.softmax_scale) is None, reason
        assert al._DECLINE[0] == reason, reason


def test_install_targets_the_impl_class(impl):
    assert al.install() is True
    assert impl.__dict__["_forward_prefix_kv_slice_npu"]._h3_fused_prepost is True
    with pytest.raises(AttributeError):  # already patched: nothing to install
        al.install()


def test_other_shapes_and_errors_use_the_shipped_method(impl, capsys, monkeypatch):
    import torch

    calls = []
    sentinel = object()

    def shipped(self, query, key, value, extra):
        calls.append(query.shape)
        return sentinel

    impl._forward_prefix_kv_slice_npu = shipped
    assert al.install() is True
    stub, x = _Stub(), torch.zeros(2, 4, 8, dtype=torch.bfloat16)
    # 3-D input is outside the fast-path contract: the shipped method answers.
    assert impl._forward_prefix_kv_slice_npu(stub, x, x, x, {}) is sentinel
    assert impl.__dict__["_forward_prefix_kv_slice_npu"] is not shipped

    def broken(*args):
        raise RuntimeError("kernel launch failed")

    monkeypatch.setattr(al, "_fast_path", broken)
    # 单次异常只让本次调用走出厂方法, 快路径保持安装(不永久卸载); 恢复后下一次仍走快路径。
    assert impl._forward_prefix_kv_slice_npu(stub, x, x, x, {}) is sentinel
    assert impl.__dict__["_forward_prefix_kv_slice_npu"] is not shipped
    assert "H3_ATTN_FUSED_PREPOST FALLBACK call=1 RuntimeError" in capsys.readouterr().out
    assert len(calls) == 2
    fast_out = object()
    monkeypatch.setattr(al, "_fast_path", lambda *args: fast_out)
    assert impl._forward_prefix_kv_slice_npu(stub, x, x, x, {}) is fast_out
    assert len(calls) == 2


def test_sequence_lengths_are_runtime_arguments():
    """S / S_PAD must stay runtime arguments: a constexpr S recompiles both kernels for every new prompt length."""
    bnsd = {p.name: p for p in al._to_bnsd_kernel.params}
    bsnd = {p.name: p for p in al._to_bsnd_kernel.params}
    for name in ("S", "S_PAD"):  # no constexpr and no value-based specialization either
        assert not bnsd[name].is_constexpr and bnsd[name].do_not_specialize, name
    assert not bsnd["S"].is_constexpr and bsnd["S"].do_not_specialize
    for name in ("ROWS", "OUT_FP16"):  # tl.arange bounds and dtype switches must stay constexpr
        assert bnsd[name].is_constexpr, name
    for name in ("C", "ROWS"):
        assert bsnd[name].is_constexpr, name


@pytest.mark.skipif(os.environ.get("H3_TEST_NPU") != "1", reason="needs an idle NPU: H3_TEST_NPU=1 pytest ...")
def test_new_sequence_lengths_do_not_add_compiled_binaries(tmp_path, monkeypatch):
    """Cold cache + five sequence lengths: exactly two _to_bnsd (bf16, fp16) and one _to_bsnd binary."""
    import torch

    cache = tmp_path / "triton-cache"
    monkeypatch.setenv("TRITON_CACHE_DIR", str(cache))
    for kernel in (al._to_bnsd_kernel, al._to_bsnd_kernel):  # forget what earlier tests compiled in this process
        kernel.device_caches.clear()
    al._warmup("npu:0")  # the load-time warmup of install(): must compile the binaries the service uses
    for seq in (300, 301, 512, 513, 16504):  # mixes S % 16 == 0 and != 0, padded and exact multiples
        qkv = torch.zeros(1, seq, 3, 28, 128, dtype=torch.bfloat16, device="npu:0")
        out = al._to_bnsd(qkv[:, :, 0], 1.0 / 256, torch.bfloat16)  # q/k layout and strides of the service
        al._to_bnsd(qkv[:, :, 1], 1.0 / 256, torch.float16)  # v
        al._to_bsnd(out, seq, 256.0)
        torch.npu.synchronize()
    names = sorted(p.name for p in cache.rglob("*.ttir"))
    assert names == ["_to_bnsd_kernel.ttir", "_to_bnsd_kernel.ttir", "_to_bsnd_kernel.ttir"]


@pytest.mark.parametrize("shape", [(1, 16504, 3584), (1, 16504, 28, 64), (1, 16504, 3584, 128)])
def test_bad_layout_rejected_before_allocation(shape):
    import torch

    x = torch.empty(shape, device="meta", dtype=torch.bfloat16)
    with pytest.raises(ValueError):
        al._to_bnsd(x, 1.0, torch.bfloat16)
