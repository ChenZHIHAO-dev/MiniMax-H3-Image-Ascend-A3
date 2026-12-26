"""H3_NORM_OPT=1 的 CPU 回归: 分段内核包装逻辑、合同外形状与调用失败时回到引擎函数。

不依赖 NPU(CPU 张量不满足合同, 分段内核不会被调用), 不写 /tmp。
"""
import inspect

import torch

from scripts.diagnose import h3_norm_opt


class _Engine:
    """假的引擎函数: 记录调用次数, 返回输入加一。"""

    def __init__(self):
        self.calls = 0

    def __call__(self, x, *args, **kwargs):
        self.calls += 1
        return x + 1


def test_segments_cover_hidden_size():
    assert 4096 + 1024 + 256 == h3_norm_opt.HIDDEN
    assert h3_norm_opt.BLOCK > h3_norm_opt.HIDDEN  # 行内平方和仍用带掩码的 8192 宽块


def test_row_variance_keeps_the_engine_reduction():
    # 逐位一致的前提: 平方和仍是对同一个带掩码 8192 宽块的一次 tl.sum, 不能改成各段分别求和。
    source = inspect.getsource(h3_norm_opt._rms_kernel.fn)
    assert "tl.sum(xf * xf, axis=0) / hidden_size" in source
    assert "mask = columns < hidden_size" in source
    assert source.count("tl.sum(") == 1


def test_fast_path_declines_cpu_tensors():
    x = torch.zeros(16, h3_norm_opt.HIDDEN, dtype=torch.bfloat16)
    table = torch.zeros(4, h3_norm_opt.HIDDEN, dtype=torch.bfloat16)
    indices = torch.arange(16) % 4
    weight = torch.zeros(h3_norm_opt.HIDDEN, dtype=torch.bfloat16)
    rows, reason = h3_norm_opt._contract(x, indices, table, table)
    assert rows == 0 and "device=cpu" in reason  # 设备不是 NPU
    assert h3_norm_opt._fast_rms(x, weight, table, table, indices, h3_norm_opt.EPS) == (None, reason)


def test_fast_rms_takes_the_service_eps(monkeypatch):
    # 服务的 norm_eps 是 1e-5(transformer/config.json), 不是自检用的 1e-6: 快路径不能只认 1e-6,
    # 否则服务里每次都悄悄回到引擎内核(之前就因此从未生效)。eps 原样传给内核。
    x = torch.zeros(16, h3_norm_opt.HIDDEN, dtype=torch.bfloat16)
    table = torch.zeros(4, h3_norm_opt.HIDDEN, dtype=torch.bfloat16)
    indices = torch.zeros(16, dtype=torch.int64)
    weight = torch.zeros(h3_norm_opt.HIDDEN, dtype=torch.bfloat16)
    launched = []
    monkeypatch.setattr(h3_norm_opt, "_contract", lambda *args: (16, ""))
    monkeypatch.setattr(h3_norm_opt, "_launch", lambda kernel, rows, *args, **kwargs: launched.append((rows, args)))
    output, reason = h3_norm_opt._fast_rms(x, weight, table, table, indices, 1e-5)
    assert output is not None and reason == "" and output.shape == x.shape
    scalars = [arg for arg in launched[0][1] if isinstance(arg, float)]
    assert launched[0][0] == 16 and scalars == [1e-5]


def test_wrap_uses_the_fast_path_and_passes_kwargs_to_the_engine(capsys):
    engine = _Engine()
    x = torch.zeros(2, 3)

    def fast(value, *args):
        return value * 2, ""

    replaced = h3_norm_opt._wrap(engine, fast, "fn", debug=False)
    assert torch.equal(replaced(x), x * 2) and engine.calls == 0
    assert torch.equal(replaced(x, scale=1), x + 1) and engine.calls == 1
    assert "FALLBACK" not in capsys.readouterr().out
    assert replaced._h3_norm_opt is True


def test_wrap_falls_back_per_call_and_keeps_the_fast_path_installed(capsys):
    engine = _Engine()
    x = torch.zeros(2, 3)
    attempts = []
    fail = [True]

    def fast(value, *args):
        attempts.append(1)
        if fail[0]:
            raise RuntimeError("launch failed")
        return value * 2, ""

    replaced = h3_norm_opt._wrap(engine, fast, "fn", debug=False)
    assert torch.equal(replaced(x), x + 1) and engine.calls == 1
    assert "H3_NORM_OPT FALLBACK fn call=1 RuntimeError: launch failed" in capsys.readouterr().out
    # 单次异常只回退当次: 下一次调用仍先尝试快路径, 快路径恢复后继续使用。
    fail[0] = False
    assert torch.equal(replaced(x), x * 2) and engine.calls == 1 and len(attempts) == 2
    assert capsys.readouterr().out == ""


def test_wrap_falls_back_when_the_fast_path_declines(capsys):
    engine = _Engine()
    x = torch.zeros(2, 3)
    replaced = h3_norm_opt._wrap(engine, lambda *args: (None, "norm weight"), "fn", debug=False)
    assert torch.equal(replaced(x), x + 1) and engine.calls == 1
    assert "FALLBACK" not in capsys.readouterr().out


def test_wrap_debug_reports_a_declined_shape_once(capsys):
    # 调试模式下快路径不接的形状要打印原因: 服务里的 eps 或布局不匹配时不能悄悄回到引擎内核。
    engine = _Engine()
    x = torch.zeros(2, 3)
    replaced = h3_norm_opt._wrap(engine, lambda *args: (None, "shape=(2, 3)"), "fn", debug=True)
    assert torch.equal(replaced(x), x + 1) and torch.equal(replaced(x), x + 1)
    lines = [line for line in capsys.readouterr().out.splitlines() if "H3_NORM_OPT" in line]
    assert len(lines) == 1 and lines[0].startswith("H3_NORM_OPT DEBUG rank=0 fn shape=")
    assert "DECLINED shape=(2, 3)" in lines[0]
