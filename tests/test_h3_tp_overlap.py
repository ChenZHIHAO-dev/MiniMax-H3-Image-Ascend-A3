"""H3_TP_OVERLAP: 分块规则、安装门控与 forward 的调用次序(CPU 上用假的通信)。"""
import importlib
import sys
import types

import pytest
import torch

from scripts.diagnose import h3_tp_overlap as overlap

NAME = "vllm_omni.diffusion.models.minimax_h3.minimax_h3_blocks"


class _FakeDist:
    def __init__(self, log, votes=0):
        self.log, self.votes = log, votes

    @staticmethod
    def is_available():
        return True

    @staticmethod
    def is_initialized():
        return True

    def all_reduce(self, tensor, group=None, async_op=False):
        self.log.append(f"all_reduce rows={tensor.shape[0]} async={async_op}")
        if async_op:
            return types.SimpleNamespace(wait=lambda: self.log.append("work.wait"))
        if self.votes:
            tensor.add_(self.votes)  # 模拟另一个 rank 投反对票: 求和后非 0
        return None


class _FakeQuant:
    @staticmethod
    def apply(layer, x, bias):
        assert bias is None
        return torch.nn.functional.linear(x, layer.weight)


class _Linear:
    def __init__(self, out_features, in_features, tp_rank):
        self.weight = torch.randn(out_features, in_features).mul_(0.02)
        self.output_size, self.input_size_per_partition = out_features, in_features
        self.reduce_results, self.input_is_parallel, self.skip_bias_add = True, True, False
        self.bias, self.tp_rank, self.tp_size = None, tp_rank, 2
        self.quant_method = _FakeQuant()

    def __call__(self, x):  # 与 RowParallelLinear.forward 一样: GEMM 后同步 AllReduce
        out = self.quant_method.apply(self, x, None)
        overlap.dist.all_reduce(out)
        return out, None  # RowParallelLinear.forward 返回 (output, bias)


class _MLP:
    def __init__(self, out_features=32, in_features=64, tp_rank=0):
        self.fc1_weight = torch.randn(2 * in_features, 16)
        self.fc1 = lambda x: (torch.nn.functional.linear(x, self.fc1_weight), None)
        self.act_fn = lambda hidden: hidden[..., : hidden.shape[-1] // 2]
        self.fc2 = _Linear(out_features, in_features, tp_rank)

    def forward(self, x):
        hidden, _ = self.fc1(x)
        return self.fc2.quant_method.apply(self.fc2, self.act_fn(hidden), None)


@pytest.fixture()
def env(monkeypatch):
    log = []
    monkeypatch.setattr(overlap, "_MIN_CHUNK", 128)
    monkeypatch.setattr(overlap, "dist", _FakeDist(log))
    monkeypatch.setattr(overlap, "get_tp_group", lambda: types.SimpleNamespace(device_group="group"))
    monkeypatch.setattr(torch.npu, "synchronize", lambda: log.append("synchronize"), raising=False)
    real_mm = torch.mm
    monkeypatch.setattr(torch, "mm", lambda a, b, out=None: log.append(f"mm rows={a.shape[0]} out={out is not None}")
                        or real_mm(a, b, out=out), raising=False)
    monkeypatch.setenv("H3_TP_OVERLAP_SPLIT", "256")
    monkeypatch.setenv("H3_TP_OVERLAP_MIN_SECOND", "128")  # 用例用小张量; 默认下限见 test_split_rows
    monkeypatch.delenv("H3_DIT_NPUGRAPH", raising=False)
    module = types.SimpleNamespace(MiniMaxH3MLP=type("MiniMaxH3MLP", (_MLP,), {}))  # 每个用例独立的类
    monkeypatch.setattr(importlib.import_module(NAME.rsplit(".", 1)[0]), NAME.rsplit(".", 1)[1], module, raising=False)
    monkeypatch.setitem(sys.modules, NAME, module)
    return log


def _pipeline(tp_rank=0):
    mlp = sys.modules[NAME].MiniMaxH3MLP(tp_rank=tp_rank)
    return types.SimpleNamespace(transformer=types.SimpleNamespace(blocks=[types.SimpleNamespace(mlp=mlp)]))


def test_split_rows(env):
    # 默认下限 4096 行: 第二块不足时整块走引擎路径(小 M 子块会换 GEMM 内核, 结果不再逐位一致)
    assert overlap.split_rows(8192 + 4095, 8192) == 0
    assert overlap.split_rows(8192 + 4096, 8192) == 8192
    assert overlap.split_rows(16528, 8192) == 8192  # 4K 请求的 M: 8192 + 8336
    assert overlap.split_rows(16528, 12288) == 12288  # 4K 请求的 M: 12288 + 4240
    assert overlap.split_rows(16528, 13056) == 0  # 第二块只剩 3472 行
    assert overlap.split_rows(383, 256, 128) == 0  # 不足 SPLIT + 下限: 整块走引擎路径
    assert overlap.split_rows(384, 256, 128) == 256
    assert overlap._split() == 256


def test_split_rounds_down_to_128(monkeypatch):
    monkeypatch.setenv("H3_TP_OVERLAP_SPLIT", "8200")
    assert overlap._split() == 8192
    monkeypatch.setenv("H3_TP_OVERLAP_SPLIT", "100")
    assert overlap._split() == 4096
    monkeypatch.delenv("H3_TP_OVERLAP_MIN_SECOND", raising=False)
    assert overlap._min_second() == 4096
    monkeypatch.setenv("H3_TP_OVERLAP_MIN_SECOND", "4100")
    assert overlap._min_second() == 4096


def test_install_probes_split_and_whole_write(env, capsys):
    pipeline = _pipeline()
    original = type(pipeline.transformer.blocks[0].mlp).forward
    assert overlap.install(0, pipeline) is True
    assert type(pipeline.transformer.blocks[0].mlp).forward is not original
    out = capsys.readouterr().out
    # 安装探针: M = SPLIT + 128 与 M = 16528 分两块直写, M = 256 整块直写, 各自与引擎 GEMM 逐位一致; 然后两个 rank 投票
    assert "PROBE rows=384 first=256 bitwise_same=True" in out
    assert "PROBE rows=256 first=0 bitwise_same=True" in out
    assert "PROBE rows=16528 first=256 bitwise_same=True" in out
    assert "H3_TP_OVERLAP rank=0 ENABLED split=256 probe_bitwise_same=True" in out
    assert env == ["mm rows=256 out=True", "mm rows=128 out=True", "mm rows=256 out=True",
                   "mm rows=256 out=True", "mm rows=16272 out=True", "synchronize", "all_reduce rows=1 async=False"]


@pytest.mark.parametrize("attr, value, reason", [
    ("tp_size", 1, "tp=1"),
    ("reduce_results", False, "fc2_contract"),
    ("input_is_parallel", False, "fc2_contract"),
    ("bias", torch.zeros(32), "fc2_bias"),
    ("output_size", 31, "fc2_shape"),
])
def test_install_declines_on_fc2_contract(env, attr, value, reason, capsys):
    pipeline = _pipeline()
    setattr(pipeline.transformer.blocks[0].mlp.fc2, attr, value)
    assert overlap.install(0, pipeline) is False
    assert f"DISABLED {reason}" in capsys.readouterr().out
    assert not hasattr(sys.modules[NAME].MiniMaxH3MLP.forward, "_h3_tp_overlap")
    assert env == []  # 条件不满足时不做任何设备计算或集合通信


def test_install_declines_without_dist_or_with_npugraph(env, monkeypatch, capsys):
    pipeline = _pipeline()
    monkeypatch.setattr(overlap, "dist", None)
    assert overlap.install(0, pipeline) is False
    assert "DISABLED dist_not_initialized" in capsys.readouterr().out
    monkeypatch.setattr(overlap, "dist", _FakeDist([]))
    monkeypatch.setenv("H3_DIT_NPUGRAPH", "1")
    assert overlap.install(0, pipeline) is False
    assert "DISABLED npugraph" in capsys.readouterr().out
    assert env == []


def test_install_declines_on_probe_mismatch(env, monkeypatch, capsys):
    pipeline = _pipeline()
    original = _FakeQuant.apply

    def different(layer, x, bias):
        return original(layer, x, bias) + 1  # 引擎结果与直接写入的 GEMM 不同

    monkeypatch.setattr(_FakeQuant, "apply", staticmethod(different))
    assert overlap.install(0, pipeline) is False
    out = capsys.readouterr().out
    assert "DISABLED probe" in out and "PROBE rows=384 first=256 bitwise_same=False" in out
    assert not hasattr(sys.modules[NAME].MiniMaxH3MLP.forward, "_h3_tp_overlap")


def test_install_declines_when_probe_raises(env, monkeypatch, capsys):
    def failing(layer, x, bias):
        raise RuntimeError("engine gemm failed")

    monkeypatch.setattr(_FakeQuant, "apply", staticmethod(failing))
    assert overlap.install(0, _pipeline()) is False
    out = capsys.readouterr().out
    assert "PROBE_ERROR RuntimeError" in out and "DISABLED probe" in out
    assert "all_reduce rows=1 async=False" in env  # 出错的 rank 仍然到达投票, 对端不会卡在集合通信里


def test_install_declines_when_other_rank_votes_no(env, monkeypatch, capsys):
    monkeypatch.setattr(overlap, "dist", _FakeDist([], votes=1))
    assert overlap.install(0, _pipeline()) is False
    out = capsys.readouterr().out
    assert "DISABLED probe" in out and "本 rank 一致=True" in out


def test_forward_order_and_small_rows_use_engine(env):
    pipeline = _pipeline()
    mlp = pipeline.transformer.blocks[0].mlp
    patched = type(mlp)
    engine_forward = _MLP.forward
    assert overlap.install(0, pipeline) is True
    assert getattr(patched.forward, "_h3_tp_overlap", False) and patched.forward is not engine_forward
    env.clear()  # 安装期探针也会调用 torch.mm
    x = torch.randn(396, 16)  # first=256, tail=140
    assert torch.equal(patched.forward(mlp, x), engine_forward(mlp, x))  # 分块路径与引擎路径逐位一致
    assert env == [
        "mm rows=256 out=True",
        "all_reduce rows=256 async=True",
        "mm rows=140 out=True",
        "work.wait",
        "all_reduce rows=140 async=False",
    ]
    env.clear()
    small = torch.randn(383, 16)
    assert torch.equal(patched.forward(mlp, small), engine_forward(mlp, small))
    # 小 M 走引擎路径: 只有引擎自己的整块同步 AllReduce, 没有分块 GEMM
    assert env == ["all_reduce rows=383 async=False"]
    env.clear()
    x3 = torch.randn(400, 2, 16)  # fc1 -> [400, 2, 128] -> act -> [400, 2, 64]: 三维 hidden 整块走引擎路径
    assert torch.equal(patched.forward(mlp, x3), engine_forward(mlp, x3))
    assert env == ["all_reduce rows=400 async=False"]


def test_double_install_is_idempotent(env, capsys):
    pipeline = _pipeline()
    assert overlap.install(0, pipeline) is True
    assert overlap.install(0, pipeline) is True
    assert capsys.readouterr().out.count("ENABLED") == 1


def test_split_floor_for_either_subgemm(monkeypatch):
    monkeypatch.setenv("H3_TP_OVERLAP_SPLIT", "512")
    monkeypatch.setenv("H3_TP_OVERLAP_MIN_SECOND", "128")
    assert (overlap._split(), overlap._min_second()) == (4096, 4096)


def test_forward_uses_plan_checked_at_install(env, monkeypatch):
    pipeline = _pipeline()
    assert overlap.install(0, pipeline)
    env.clear()
    monkeypatch.setenv("H3_TP_OVERLAP_SPLIT", "8192")
    pipeline.transformer.blocks[0].mlp.forward(torch.randn(396, 16))
    assert "all_reduce rows=256 async=True" in env


def test_oversized_plan_declines_before_gemm(env, monkeypatch):
    monkeypatch.setenv("H3_TP_OVERLAP_SPLIT", "1000000")
    assert not overlap.install(0, _pipeline())
    assert env == ["all_reduce rows=1 async=False"]


def test_dispatch_log_excludes_unsplit_rows(env, capsys):
    pipeline = _pipeline()
    assert overlap.install(0, pipeline)
    mlp = pipeline.transformer.blocks[0].mlp
    mlp.forward(torch.randn(383, 16))
    assert "DISPATCHED" not in capsys.readouterr().out
    mlp.forward(torch.randn(396, 16))
    assert "rank=0 DISPATCHED calls=1 rows=396 first=256 second=140" in capsys.readouterr().out
