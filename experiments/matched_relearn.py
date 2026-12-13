"""Exploratory paired relearning after equal behavioral floor in composition."""
from .matched_followup import *
def curve(t,m):
    x,y,k=t.grid(1)
    X,Y,K=t.grid(2)
    good=m(X).argmax(1).view_as(Y)==Y
    b=copy.deepcopy(m).requires_grad_(True)
    opt=torch.optim.AdamW(b.parameters(),lr=.0003,weight_decay=.05,fused=True)
    torch.manual_seed(480000+t.seed)
    out={}
    for part in range(4):
        idx=torch.randint(y.size(1),(64,4,64),device='cuda')+torch.arange(4,device='cuda')[None,:,None]*y.size(1)
        for i,batch in enumerate(idx.flatten(1),part*64+1):
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(b(x[batch]),y.flatten()[batch]).backward()
            opt.step()
            if i in [16,64,128,256]:
                with torch.no_grad():out[i]=metrics(b(X),Y,K,good)
    return out
if __name__=="__main__":
    for s in perms:
        data=load(paths(s)[0])
        if min(data['dev'])<.9:continue
        path=dest/f'{s}-relearn.json'
        if path.exists():continue
        t=task(s)
        p=run_model(t,data['model'])
        torch.manual_seed(700000+s)
        rand=Decoder(5,t.length).cuda().requires_grad_(False)
        X,Y,K=t.grid(2)
        switch=read(dest/f'{s}-P.json')['severe']
        x,y=t.batch(1600,True,s*100000+95000)
        before,state0=advance(t,data,x[:switch],y[:switch],.8)
        row={}
        for name in ['continued','decay','scratch']:
            m=rand if name=='scratch' else advance(t,state0,x[switch:],y[switch:],.05 if name=='decay' else .8)[0]
            entry=dict(start=accuracy(m(X),Y,K),curve=curve(t,m))
            if name!='scratch':
                entry['matrix']=matrix(t,p,m,rand,2)
                torch.save(m.state_dict(),dest/f'{s}-{name}-endpoint.pt')
            row[name]=entry
            print(s,name,entry['start'][1],[round(v['a'][1],3) for v in entry['curve'].values()],flush=True)
        path.write_text(json.dumps(row))
