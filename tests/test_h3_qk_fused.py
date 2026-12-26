"""CPU regression for the install / fallback logic of scripts/diagnose/h3_qk_fused.py."""
import importlib
import sys

import pytest
import torch

from scripts.diagnose import h3_qk_fused as qk

NAME = "vllm_omni.diffusion.models.minimax_h3.minimax_h3_blocks"


class _Blocks:
    """Stands in for minimax_h3_blocks, whose attribute install() patches."""

    def __init__(self):
        self.calls = []

    def fused_qk_norm_rope(self, q, k, *args, **kwargs):
        self.calls.append((q, k, *args, kwargs))
        return ("engine", q)


@pytest.fixture()
def blocks(monkeypatch):
    module = _Blocks()
    monkeypatch.setattr(importlib.import_module(NAME.rsplit(".", 1)[0]), NAME.rsplit(".", 1)[1], module, raising=False)
    monkeypatch.setitem(sys.modules, NAME, module)
    return module


def _inputs(dtype=torch.bfloat16, table_dtype=torch.float32, rows=300):
    qkv = torch.zeros(rows, 3 * 8 * 128, dtype=dtype)
    q = qkv[:, : 8 * 128].view(rows, 8, 128)
    k = qkv[:, 8 * 128: 2 * 8 * 128].view(rows, 8, 128)
    weight = torch.ones(128, dtype=dtype)
    return q, k, weight, torch.ones(rows, 96, dtype=table_dtype)


def test_contract_is_checked_before_any_kernel_launch(monkeypatch):
    def no_launch(*args, **kwargs):
        raise AssertionError("kernel launched outside the contract")

    monkeypatch.setattr(qk, "_qk_norm_rope_kernel", no_launch)
    good = _inputs()
    cases = {  # reason -> inputs; every entry is outside the contract
        "dtype": _inputs(dtype=torch.float32),
        "table dtype": _inputs(table_dtype=torch.float64),
        "table rows": (*_inputs()[:3], good[3][: 299]),
        "weight": (good[0], good[1], torch.ones(64, dtype=torch.bfloat16), good[3]),
        "head stride": (good[0].transpose(1, 2).contiguous().transpose(1, 2), *good[1:]),
    }
    for name, (q, k, weight, table) in cases.items():
        assert qk._fused(q, k, weight, weight, table, 1e-5) is None, name
        assert qk._DECLINE[0] == "contract", name


def test_wrapper_fast_path_and_engine_arguments(monkeypatch):
    q, k, weight, table = _inputs()
    fast = ("fast", q)
    monkeypatch.setattr(qk, "_fused", lambda *args: fast)
    engine = _Blocks()
    fused = qk._wrapper(engine.fused_qk_norm_rope, False)
    assert fused._h3_qk_fused is True
    assert fused(q, k, weight, weight, table, 1e-5) is fast  # positional arguments only: the kernel
    assert not engine.calls
    assert fused(q, k, weight, weight, table, 1e-5, "extra") == ("engine", q)  # anything else: the engine
    assert fused(q, k, weight, weight, table, 1e-5, flag=1) == ("engine", q)
    last = engine.calls[-1]
    assert last[:6] == (q, k, weight, weight, table, 1e-5) and last[6] == {"flag": 1}


def test_wrapper_decline_and_exception_use_the_engine(monkeypatch, capsys):
    q, k, weight, table = _inputs()
    engine = _Blocks()
    answer = {"mode": "decline"}

    def fake(*args):
        if answer["mode"] == "raise":
            raise RuntimeError("kernel launch failed")
        return None if answer["mode"] == "decline" else ("fast", q)

    monkeypatch.setattr(qk, "_fused", fake)
    fused = qk._wrapper(engine.fused_qk_norm_rope, False)
    assert fused(q, k, weight, weight, table, 1e-5) == ("engine", q)  # declined shape
    answer["mode"] = "raise"
    assert fused(q, k, weight, weight, table, 1e-5) == ("engine", q)
    assert "H3_QK_FUSED FALLBACK call=1 RuntimeError" in capsys.readouterr().out
    answer["mode"] = "fast"
    # 单次异常只回退当次: 快路径保持安装, 恢复后下一次调用继续使用。
    assert fused(q, k, weight, weight, table, 1e-5) == ("fast", q)
    assert len(engine.calls) == 2


def test_install_patches_once(blocks, monkeypatch, capsys):
    probes = []
    monkeypatch.setattr(qk, "_probe", lambda *args: probes.append(args) or 0.25)
    original = blocks.fused_qk_norm_rope
    assert qk.install(0, torch.device("cpu")) is True
    patched = blocks.fused_qk_norm_rope
    assert patched is not original and patched._h3_qk_fused is True
    assert "H3_QK_FUSED rank=0 INSTALLED rows=128 device=cpu probe_ms=0.25 debug=False" in capsys.readouterr().out
    assert qk.install(0, torch.device("cpu")) is None  # already patched: no second probe
    assert blocks.fused_qk_norm_rope is patched and len(probes) == 1


def test_install_failure_keeps_the_engine_function(blocks, monkeypatch):
    def failing(*args):
        raise RuntimeError("probe mismatch")

    monkeypatch.setattr(qk, "_probe", failing)
    original = blocks.fused_qk_norm_rope
    with pytest.raises(RuntimeError, match="probe mismatch"):
        qk.install(1, torch.device("cpu"))
    assert blocks.fused_qk_norm_rope == original
