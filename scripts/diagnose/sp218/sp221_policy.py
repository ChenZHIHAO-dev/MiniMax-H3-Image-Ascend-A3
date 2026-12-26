"""CPU-only hardware admission; unknown metadata retains176."""
def decision(mode,cube,vector,name=''):
    if mode not in ('auto','0','1'):return False
    if mode=='0':return False
    known=(cube,vector) in ((20,40),(24,48))
    if not known:return False
    return mode=='1' or (cube,vector)==(20,40)
