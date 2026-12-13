"""Conditional pilot on r[q[p[i]]] after two-stage replication."""
from .matched_eval import *
from . import transfer_train as tr
class Triple(Decoder):
    def __init__(self,n,length):
        super().__init__(n,length)
        self.blocks.append(tr.pilot.Block())
class Three(Task):
    def __init__(self,s):
        self.seed,self.n,self.length,self.name=s,5,19,'three'
        rng=random.Random(9000+s)
        table=list(range(5))
        rng.shuffle(table)
        self.table=torch.tensor(table,device='cuda')
        self.inverse=self.table.argsort()
        arrays=list(itertools.permutations(range(5)))
        drawn=rng.sample(range(119**3),16000)
        triples=[(arrays[1+j%119],arrays[1+j//119%119],arrays[1+j//119**2]) for j in drawn]
        self.parts=[torch.tensor([[i,*p,*q,*r,r[q[p[i]]]] for p,q,r in group for i in range(5)],device='cuda')
            for group in [triples[256:],triples[:128],triples[128:256]]]
    def encode(self,rows,key,rule,badge):
        return torch.cat([rows[:,1:-1],torch.stack([key+5,rule+10,badge+13,rows[:,0]],1)],1)
    def batch(self,steps,shortcut,seed):
        x,y=super().batch(steps,shortcut,seed)
        if seed%100000<3200:
            gen=torch.Generator(device='cuda').manual_seed(seed+300000000)
            a=x.view(-1,19)
            choice=torch.randint(3,(len(a),),device='cuda',generator=gen)
            for j in range(3):
                mask=choice!=j if seed%100000<1200 else choice==j
                a[mask,5*j:5*j+5]=torch.arange(5,device='cuda')
            labels=a[:,-1]
            for j in (0,5,10):labels=a[torch.arange(len(a),device='cuda'),j+labels]
            y=torch.where(a[:,-3]==10,labels,y.flatten()).view_as(y)
        return x,y
def model(t,state):
    m=Triple(5,t.length).cuda()
    m.load_state_dict(state)
    return m.requires_grad_(False)

@torch.no_grad()
def bridge(t,p,m,rand,j):
    def hidden(net,split):
        x=t.grid(split)[0].chunk(4)[1]
        c={}
        net(x,c)
        return c[f'{j}r'].view(-1,5,64).mean(1)
    rows=t.parts[2]
    ix=torch.arange(len(rows),device='cuda')
    rec=ix.repeat(8)
    src=torch.cat([ix.roll(5*k) for k in range(1,9)])
    y=rows[rec,0]
    for h in range(3):y=rows[src if h<=j else rec,1+h*5+y]
    ok=(y!=rows[src,-1])&(y!=rows[rec,-1])
    src,rec,y=src[ok],rec[ok],y[ok]
    x=t.grid(2)[0].chunk(4)[1].view(-1,5,t.length)
    def score(donor,which):
        results=[]
        for a,b,c in zip(rec.split(512),which.split(512),y.split(512)):
            z=p(x[a].flatten(0,1),edit={f'{j}r':lambda old:donor[b].repeat_interleave(5,0)})
            results.append(z.argmax(1).view(-1,5)==c[:,None])
        return float(torch.cat(results).float().mean())
    d=hidden(m,2)
    aligned=fitmap(hidden(m,1),hidden(p,1))(d)
    return dict(parent=score(hidden(p,2),src),raw=score(d,src),aligned=score(aligned,src),
        wrong=score(aligned,(src+235)%len(rows)),random=score(fitmap(hidden(rand,1),hidden(p,1))(hidden(rand,2)),src))
if __name__=='__main__':
    assert 'gates True True' in (dest/'matrix.log').read_text()
    for s in [951,952,953]:
        t=Three(s)
        data=load(train(t,'parent',6000,factory=Triple))
        p=model(t,data['model'])
        x,y,k=t.grid(2)
        ans=dict(dev=data['dev'],parent=accuracy(p(x),y,k))
        if min(data['dev'])>=.9:
            run(t,'T',data,data,factory=Triple)
            snaps=load(dest/f'{s}-T.pt')
            row=read(dest/f'{s}-T.json')
            torch.manual_seed(700000+s)
            rand=Triple(5,19).cuda().requires_grad_(False)
            for name,i in [('half',row['chosen'].get('50',{}).get('step')),('severe',row['chosen'].get('90',{}).get('step')),('complete',row['severe']),('end',1600)]:
                if i is None:continue
                m=model(t,snaps[i])
                ans[name]=dict(step=i,acc=accuracy(m(x),y,k),first=bridge(t,p,m,rand,0),second=bridge(t,p,m,rand,1))
        (dest/f'{s}-triple.json').write_text(json.dumps(ans))
        print(s,ans['parent'],flush=True)
