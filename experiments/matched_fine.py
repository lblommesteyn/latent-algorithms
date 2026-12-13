from .matched_train import *
for s in arith:
    data=list(map(load,paths(s)))
    if min(min(r['dev']) for r in data)<.9:continue
    for a,w in zip('EL',data):
        for b,h in zip('EL',data):
            run(task(s),a+b,w,h,fine=True)
