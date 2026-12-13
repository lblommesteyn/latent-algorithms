from . import matched_train as train,matched_eval as ev
sub=train.dest/'pressure'
sub.mkdir(exist_ok=True)
train.dest=ev.dest=sub
train.pressure=True
for s in train.arith:
    data=list(map(train.load,train.paths(s)))
    if min(min(r['dev']) for r in data)<.9:continue
    for a,w in zip('EL',data):
        for b,h in zip('EL',data):
            train.run(train.task(s),a+b,w,h)
            train.run(train.task(s),a+b,w,h,fine=True)
    ev.evaluate_seed(s)
