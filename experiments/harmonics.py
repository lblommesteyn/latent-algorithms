"""Exploratory tests in the actual readout and clean class-mean spaces."""
from .geometry import *

def analyze(model):
    a,b = pilot.pools[0].repeat_interleave(P,0).T
    k = torch.arange(P,device='cuda').repeat(len(pilot.pools[0]))
    train,_ = states(model,pilot.encode(a,b,k,torch.zeros_like(k),torch.zeros_like(k)))
    x,z,_,s,_,d = cases(2)
    keep = (d>=2)&(d<=P-2)
    x,z,s = x[keep],z[keep],s[keep]
    clean,base = states(model,x)
    bad,flipped = states(model,z)
    new = (base.argmax(1)==s)&(flipped.argmax(1)!=s)
    def effect(logits):
        return [float((margin(logits,s)-margin(flipped,s)).mean()),
                int((new&(logits.argmax(1)==s)).sum()),
                int(((flipped.argmax(1)==s)&(logits.argmax(1)!=s)).sum())]
    output = {}
    for name in ('pre','mlp','normalized'):
        centroids = torch.stack([train[name][(a+b)%P==i].mean(0) for i in range(P)])
        u = centroids-centroids.mean(0)
        delta = clean[name]-bad[name]
        for label,matrix in [('circle',u.T@circle(torch.arange(P,device='cuda')).float()),('classes',u[:-1].T)]:
            basis = torch.linalg.qr(matrix).Q
            change = delta@basis@basis.T
            def score(v):
                if name=='pre':
                    return model.read(v+model.blocks[1].mlp(v))
                if name=='mlp':
                    return model.read(bad['pre']+v)
                return model.read[1](v)
            output[name+'_'+label] = effect(score(bad[name]+change))
            output[name+'_'+label+'_rest'] = effect(score(clean[name]-change))
    def spectrum(logits):
        return torch.fft.rfft(logits[:,:P].double(),dim=1)
    def restore(coeff):
        return torch.cat([torch.fft.irfft(coeff,n=P,dim=1).float(),flipped[:,P:]],1)
    c,f = spectrum(base),spectrum(flipped)
    torch.testing.assert_close(restore(f),flipped)
    def error(coeff):
        return torch.angle(coeff[:,1]*torch.exp(2j*torch.pi*s.double()/P)).abs()*P/(2*torch.pi)
    output['phase_error'] = [float(error(v).mean()) for v in (c,f)]
    output['strength'] = [float(v[:,1].abs().mean()) for v in (c,f)]
    output['power'] = [float((v[:,1].abs().square()/v[:,1:].abs().square().sum(1)).mean()) for v in (c,f)]
    for label,indices in [('first',slice(1,2)),('higher',slice(2,None)),('all',slice(1,None))]:
        for what in ('phase','amplitude','both'):
            test = f.clone()
            if what=='phase':
                test[:,indices] = torch.polar(f[:,indices].abs(),c[:,indices].angle())
            elif what=='amplitude':
                test[:,indices] = torch.polar(c[:,indices].abs(),f[:,indices].angle())
            else:
                test[:,indices] = c[:,indices]
            output[label+'_'+what] = effect(restore(test))
    # Separate the MLP update from its direct residual bypass.
    before = bad['pre']
    output['bypass'] = effect(model.read(clean['pre']+bad['mlp']))
    output['via_mlp'] = effect(model.read(before+clean['mlp']))
    return output

if __name__=='__main__':
    report = {}
    for prefix,regime,group in [('circle','biased',[11,23,37]),('cue','mixed',settings['seeds']),
                               ('cue','biased',settings['seeds']),('geometry','biased',seeds)]:
        rows = []
        for seed in group:
            if prefix!='circle':
                configure(seed)
            rows.append(analyze(checkpoint(prefix,seed,regime,1200)))
        report[prefix+'-'+regime] = rows
    Path('results/harmonics.json').write_text(json.dumps(report,indent=2))
    for group,rows in report.items():
        print(group)
        for key in rows[0]:
            values = list(zip(*(r[key] for r in rows)))
            if len(values)==2:
                print(key,*[round(sum(v)/len(v),3) for v in values])
            else:
                print(key,round(sum(values[0])/len(rows),3),sum(values[1]),sum(values[2]))
