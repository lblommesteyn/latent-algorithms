"""Score paired runs with identical dev re-training draws and held-out conflict grids."""
from .isolation import *

@torch.no_grad()
def evaluate(t,state):
    m=run_model(t,state)
    w,b,pen,scale=fit(t,m)
    X,Y,K=t.grid(1)
    torch.manual_seed(t.seed+880000)
    trained=retrain(m,X,Y)
    d=dict(penalty=pen,scale=scale)
    for split in [1,2]:
        x,y,k=t.grid(split)
        _,_,h,z,_=features(t,m,split)
        good=z.argmax(1).view_as(y)==y
        corrected=tail(m,h+scale*(h@w+b))
        candidate=metrics(corrected,y,k,good)
        if split==1:
            d['dev']=candidate
            d['policy']='identity' if candidate['lost'] else 'affine'
        else:
            d['raw']=metrics(z,y,k,good)
            d['proposal']=candidate
            d['frozen']=d['raw'] if d['policy']=='identity' else candidate
            d['mean']=metrics(tail(m,mean(h,t.n)),y,k,good)
            d['train']=metrics(trained(x),y,k,good)
            d['copy']=float((z.chunk(4)[1].argmax(1)[k]==y[2,k]).float().mean())
    return d

def score(s):
    t=Task('large',s)
    starts={}
    for f in sorted(folder.glob(f'{s}-*.pt')):
        dest=f.with_suffix('.eval.json')
        snapshots=load(f)
        strength=f.stem.split('-')[2]
        first=snapshots[0]
        if strength in starts:
            assert all(torch.equal(v,starts[strength][key]) for key,v in first.items())
        else:starts[strength]=first
        if dest.exists():continue
        x,y,k=t.grid(2)
        r=dict(start=accuracy(run_model(t,first)(x),y,k))
        for i in (400,800):
            r[i]=evaluate(t,snapshots[i])
        dest.write_text(json.dumps(r,allow_nan=False))
        print(f.stem,*[round(r[800][q]['a'][1],3) for q in ['raw','frozen','mean','train']],flush=True)
    assert len(list(folder.glob(f'{s}-*.eval.json')))==10
if __name__=='__main__':
    for seed in cohort:score(seed)
