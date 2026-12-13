"""Isolate one answer-state path. Recipient tokens never contain donor operands."""
from .matched_eval import *
def state(m,t,split):
    x,_,_=t.grid(split)
    tokens=x.chunk(4)[1]
    cache={}
    m(tokens,cache)
    return cache['0r'].reshape(-1,5,64).mean(1),tokens

@torch.no_grad()
def matrix(t,p,m,random_model,split):
    models={'P':p,'D':m,'R':random_model}
    dev={key:state(net,t,1)[0] for key,net in models.items()}
    features={key:state(net,t,split)[0] for key,net in models.items()}
    rows=t.parts[split]
    ix=torch.arange(len(rows),device='cuda')
    # Same query, independent p and q, all recipient keys, multiple source choices per recipient.
    src=torch.cat([ix.roll(5*i) for i in range(1,17)])
    rec=ix.repeat(16)
    middle=rows[src,1+rows[rec,0]]
    target=rows[rec,6+middle]
    valid=(target!=rows[rec,-1])&(target!=rows[src,-1])
    valid &= (rows[src,6:11]!=rows[rec,6:11]).any(1)
    src,rec,target=[v[valid] for v in (src,rec,target)]
    wrong=(src+47*5)%len(rows)
    assert torch.equal(rows[src,0],rows[rec,0])
    tokens=state(p,t,split)[1].reshape(-1,5,t.length)
    ans={'n':len(src)*5}
    for to in ['P','D']:
        recipient=models[to]
        # Cache block zero on recipient alone. Replace only its last hidden vector.
        x=tokens.flatten(0,1)
        h=recipient.blocks[0](recipient.emb(x)+recipient.pos,0,None,None)
        assert torch.allclose(recipient.read(recipient.blocks[1](h,1,None,None)[:,-1]),recipient(x),atol=1e-4)
        h=h.view(-1,5,t.length,64)
        def score(z,which=src):
            hits=[]
            for r,q,y in zip(rec.split(1024),which.split(1024),target.split(1024)):
                a=h[r]
                a[:,:,-1]=z[q,None]
                v=recipient.blocks[1](a.flatten(0,1),1,None,None)
                hits.append(recipient.read(v[:,-1]).argmax(1).view(-1,5)==y[:,None])
            return float(torch.cat(hits).float().mean())
        for frm in ['P','D','R']:
            name=frm+to
            z=features[frm]
            mapped=fitmap(dev[frm],dev[to])(z)
            ans[name]=dict(raw=score(z),aligned=score(mapped),wrong=score(mapped,wrong),
                shuffled=score(fitmap(dev[frm],dev[to].roll(37*5,0))(z)))
            if frm=='D':
                # Same-dimensional ridge, trained only on query-conditioned means.
                def querymean(v):return v.reshape(-1,5,64).mean(0).repeat(len(v)//5,1)
                ans[name]['query']=score(fitmap(querymean(dev[frm]),dev[to])(querymean(z)))
                # Equal-size bridge trained on random hidden states and applied to the actual donor.
                ans[name]['random_map']=score(fitmap(dev['R'],dev[to])(z))
        a=ans['D'+to]
        ans['adv'+to]=a['aligned']-max(a['wrong'],a['shuffled'],a['query'],a['random_map'],ans['R'+to]['aligned'],ans['R'+to]['raw'])
    return ans

def repair(t,p,m,dev):
    x,y,k=t.grid(1)
    h,z,c,_,_=parts(t,m,1)
    rows=t.parts[1]
    middle=rows[torch.arange(len(rows),device='cuda'),1+rows[:,0]]
    def probe(v,labels):
        X=v.chunk(4)[1].reshape(-1,5,64).mean(1)
        a,b=X.chunk(2)
        l,r=labels.chunk(2)
        pred=fitmap(a,F.one_hot(l,5).float())(b)
        return float((pred.argmax(1)==r).float().mean())
    gap=[probe(c,middle),probe(h,rows[:,-1])]
    with torch.enable_grad():
        m.requires_grad_(True)
        loss=F.cross_entropy(m(x),y.flatten())
        grad=[float(torch.cat([g.flatten() for g in torch.autograd.grad(loss,tuple(block.parameters()),retain_graph=True)]).norm()) for block in m.blocks]
        m.requires_grad_(False)
    movement=[float(torch.cat([(u-v).flatten() for u,v in zip(a.parameters(),b.parameters())]).norm()) for a,b in zip(m.blocks,p.blocks)]
    # High usable donor-to-parent signal relative to parent-to-descendant favors downstream repair.
    choice=dict(causal=int(dev['DP']['aligned']-dev['DP']['wrong']>=dev['PD']['aligned']-dev['PD']['wrong']),
        gradient=int(grad[1]>=grad[0]),drift=int(movement[1]>=movement[0]),probe=int(gap[1]<=gap[0]))
    torch.manual_seed(t.seed+700000)
    scratch=Decoder(t.n,t.length).cuda()
    X,Y,K=t.grid(2)
    good=m(X).argmax(1).view_as(Y)==Y
    result=dict(choice=choice,grad=grad,drift=movement,probe=gap)
    for j in ('0','1','full','scratch'):
        b=copy.deepcopy(scratch if j=='scratch' else m).requires_grad_(False)
        (b.blocks[int(j)] if j.isdigit() else b).requires_grad_(True)
        params=[u for u in b.parameters() if u.requires_grad]
        opt=torch.optim.AdamW(params,lr=.0003,weight_decay=.05,fused=True)
        torch.manual_seed(480000+t.seed)
        idx=torch.randint(y.size(1),(64,4,64),device='cuda')+torch.arange(4,device='cuda')[None,:,None]*y.size(1)
        result[j]=dict(count=sum(u.numel() for u in params))
        for i,batch in enumerate(idx.flatten(1),1):
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(b(x[batch]),y.flatten()[batch]).backward()
            opt.step()
            if i in (16,64):
                with torch.no_grad():result[j][i]=metrics(b(X),Y,K,good)
    return result

def execute():
    cohort=[]
    for s in perms:
        t=task(s)
        row=read(dest/f'{s}-P.json')
        snaps=load(dest/f'{s}-P.pt')
        torch.manual_seed(s+700000)
        rand=Decoder(5,t.length).cuda().requires_grad_(False)
        p=run_model(t,snaps[0])
        result={'qualified':min(row['dev']['0'])>=.9}
        for label,i in [('half',row['chosen'].get('50',{}).get('step')),('severe',row['chosen'].get('90',{}).get('step')),('complete',row['severe']),('end',1600)]:
            if i is None:continue
            m=run_model(t,snaps[i])
            x,y,k=t.grid(2)
            z=m(x)
            result[label]=dict(step=i,acc=accuracy(z,y,k),copy=float((z.chunk(4)[1].argmax(1)[k]==y[2,k]).float().mean()),matrix=matrix(t,p,m,rand,2))
            print(s,label,i,round(result[label]['acc'][1],3),round(result[label]['matrix']['advP'],3),flush=True)
        if result['qualified'] and 'severe' in result:cohort.append(s)
        (dest/f'{s}-matrix.json').write_text(json.dumps(result))
    def success(label):
        rows=[read(dest/f'{s}-matrix.json') for s in cohort]
        a=[q[label]['matrix']['advP'] for q in rows if label in q]
        return len(a)>=3 and sum(a)/len(a)>=.15 and sum(v>0 for v in a)>=3
    print('gates',success('severe'),success('complete'),flush=True)
    if success('severe'):
        for s in cohort:
            t=task(s)
            row=read(dest/f'{s}-matrix.json')
            snaps=load(dest/f'{s}-P.pt')
            p=run_model(t,snaps[0])
            m=run_model(t,snaps[row['severe']['step']])
            torch.manual_seed(s+700000)
            rand=Decoder(5,t.length).cuda().requires_grad_(False)
            result=repair(t,p,m,matrix(t,p,m,rand,1))
            (dest/f'{s}-repair.json').write_text(json.dumps(result))
if __name__=='__main__':execute()
