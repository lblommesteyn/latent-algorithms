from .isolation import *
import csv
rows=[]
for group in [folder,folder/'cross',folder/'clock']:
    for f in sorted(group.glob('*.pt')):
        s,ex,w,h=f.stem.split('-')
        data=load(f)
        def vector(i):
            return torch.cat([p.flatten() for p in data[i].values()])
        p=vector(0)
        r=dict(seed=int(s),experiment=group.name,exposure=ex,weight=w,history=h)
        for i in (10,25,400,800):
            r['drift'+str(i)]=float((vector(i)-p).norm()/p.norm())
        d=json.loads(f.with_suffix('.eval.json').read_text())['800']
        for k in ['raw','frozen','train','mean']:
            r[k]=d[k]['a'][1]
            r[k+'_ok']=int(d[k]['ok'])
        rows.append(r)
with (folder/'movement.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
