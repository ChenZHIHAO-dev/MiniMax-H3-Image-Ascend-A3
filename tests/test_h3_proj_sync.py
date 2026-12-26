"""scripts/diagnose/h3_proj_sync.py 的 CPU 回归：直接重算、异常回退、单 rank 透传。"""
import pytest

from scripts.diagnose import h3_proj_sync


class _Cache:
    """代替 ExactProjectionCache：记录出厂 project 是否被调用。"""

    def __init__(self):
        self.calls = []

    def project(self, name, module, embedding, compute):
        self.calls.append(("shipped", name))
        return ("cached", name)


def _install(monkeypatch, world_size, fail=False):
    cache = _Cache()
    monkeypatch.setattr(h3_proj_sync, "_world_size", lambda: world_size)

    def compute():
        cache.calls.append(("compute", None))
        if fail:
            raise RuntimeError("compute failed")
        return "computed"

    assert h3_proj_sync.install(cache, rank=0) is True
    return cache, compute


def test_multi_rank_recomputes_without_reading_the_cache(monkeypatch, capsys):
    cache, compute = _install(monkeypatch, world_size=2)
    assert cache.project("block.0", None, object(), compute) == "computed"
    assert cache.calls == [("compute", None)]
    assert "H3_NO_PROJ_SYNC rank=0 ENABLED mode=recompute" in capsys.readouterr().out


def test_multi_rank_falls_back_to_the_shipped_path_on_error(monkeypatch, capsys):
    cache, compute = _install(monkeypatch, world_size=2, fail=True)
    assert cache.project("block.0", None, object(), compute) == ("cached", "block.0")
    assert cache.calls == [("compute", None), ("shipped", "block.0")]
    assert "FALLBACK RuntimeError" in capsys.readouterr().out


def test_single_rank_keeps_the_shipped_path(monkeypatch, capsys):
    cache, compute = _install(monkeypatch, world_size=1)
    assert cache.project("block.0", None, object(), compute) == ("cached", "block.0")
    assert cache.calls == [("shipped", "block.0")]
    assert "PASSTHROUGH tp=1" in capsys.readouterr().out


def test_install_refuses_a_cache_without_project(monkeypatch):
    monkeypatch.setattr(h3_proj_sync, "_world_size", lambda: 2)
    with pytest.raises(TypeError):
        h3_proj_sync.install(object(), rank=0)
