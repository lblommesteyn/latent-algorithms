"""Exploratory test of whether per-tensor parameter norms suffice."""
from .matched_relearn import curve
from .matched_composition import *
for s in perms:
    f=dest/f'{s}-relearn.json'
    if not f.exists():continue
    t=task(s)
    p=run_model(t,load(paths(s)[0])['model'])
    torch.manual_seed(s+700000)
    rand=Decoder(5,t.length).cuda().requires_grad_(False)
    data={k:load(dest/f'{s}-{k}-endpoint.pt') for k in ['continued','decay']}
    X,Y,K=t.grid(2)
    row={}
    for source,ref in [('continued','decay'),('decay','continued')]:
        state={k:v*(data[ref][k].norm()/v.norm().clamp_min(1e-12)) for k,v in data[source].items()}
        assert all(torch.allclose(v.norm(),data[ref][k].norm(),rtol=1e-5) for k,v in state.items())
        m=run_model(t,state)
        q=matrix(t,p,m,rand,2)
        a=accuracy(m(X),Y,K)
        r=curve(t,m)
        row[source]=dict(start=a,transfer=q,curve=r)
        print(s,source,round(a[1],3),round(q['DP']['aligned'],3),round(r[256]['a'][1],3),flush=True)
    (dest/f'{s}-scale.json').write_text(json.dumps(row))
