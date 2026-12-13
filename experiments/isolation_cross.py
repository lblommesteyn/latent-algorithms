from .isolation_eval import *
import shutil
cross=folder/'cross'
cross.mkdir(exist_ok=True)
def build(seed):
    t=Task('large',seed)
    late,early=parent(t)
    sources=dict(early=early,late=late)
    ft.out=cross
    for weight,p in sources.items():
        for history,q in sources.items():
            label=f'key-{weight}-{history}'
            if label=='key-late-late':
                for suffix in ['.pt','.json','.eval.json']:
                    shutil.copyfile(folder/f'{seed}-key-intact-keep{suffix}',cross/f'{seed}-{label}{suffix}')
                continue
            state=load(p)
            opt=load(q)
            state.update(optimizer=opt['optimizer'],step=opt['step'])
            ft.plans[label]=(1,.05,.0003,1,False)
            ft.run(t,p,label,state,94000)
    for f in sorted(cross.glob(f'{seed}-*.pt')):
        snaps=load(f)
        m=run_model(t,snaps[0])
        x,y,k=t.grid(1)
        z=m(x)
        r=dict(margin=float(margin(z.chunk(4)[1][k],y[1,k])),dev=accuracy(z,y,k))
        x,y,k=t.grid(2)
        r['start']=accuracy(m(x),y,k)
        dest=f.with_suffix('.eval.json')
        if dest.exists():r.update(json.loads(dest.read_text()))
        else:
            for i in (400,800):r[i]=evaluate(t,snaps[i])
        dest.write_text(json.dumps(r,allow_nan=False))
if __name__=='__main__':
    for s in cohort:build(s)
