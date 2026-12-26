"""One invocation's computed QKV, delivered once through the original module."""
from contextlib import contextmanager
import types

@contextmanager
def projected(layer,full,raw):
    assert raw.shape==(full.shape[0],10752) and full.shape[1]==5376
    assert raw.device==full.device and raw.dtype==full.dtype
    original=layer.forward
    remaining=[raw]
    def forward(self,x):
        assert x is full and remaining,'QKV must consume the current real gather once'
        return remaining.pop(),None
    layer.forward=types.MethodType(forward,layer)
    try:
        yield
        assert not remaining,'QKV output was not consumed'
    finally:
        layer.forward=original
        remaining.clear()
