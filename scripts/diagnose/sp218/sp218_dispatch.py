"""Transformer invocation state and actual operation counts, without device sync."""
def wrap(transformer,state):
    original=transformer.forward
    ops=state.ops
    def forward(self,*args,**kwargs):
        assert not state.inside,'concurrent/reentrant SP218 invocation'
        state.inside=True
        state.sequence+=1
        state.allowed=kwargs.get('control_rows') is None
        state.active=False
        state.next_block=0
        before=(ops.rs,ops.ag,ops.agmm,ops.qkv,ops.fc1)
        try:
            result=original(*args,**kwargs)
            assert not state.active or state.next_block==50
            counts=tuple(a-b for a,b in zip((ops.rs,ops.ag,ops.agmm,ops.qkv,ops.fc1),before))
            assert counts==((100,1,100,50,50) if state.active else (0,0,0,0,0))
            return result
        finally:
            state.pending_gate = None
            state.inside=state.active=state.allowed=False
            state.rows=state.next_block=0
    return forward
