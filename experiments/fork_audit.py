"""Separate newly introduced errors from control errors and test transfer specificity."""
from .fork_recovery import features,center,configure,path,load,torch,json,Path,settings,fit
from .fork_replica import seeds
from .fork_eval import P

def audit(seed):
    configure(seed)
    a,_ = load(path(seed,'A',800))
    b,_ = load(path(seed,'keyB',800))
    w,bias,penalty,scale = fit(b)
    x,y,keep,c,h,base = features(b,2)
    def reverse(z):
        return z.chunk(4)[1].argmax(1)
    s,t = y[0],y[2]
    new = keep&(reverse(a(x))==s)&(reverse(base)!=s)
    edited = h+scale*(h@w+bias)
    recovered = reverse(b.read(edited+b.blocks[1].mlp(edited)))
    final = c['1r']
    averaged = center(final)
    leave_out = (P*averaged-final)/(P-1)
    delta = (final-averaged).reshape(4,-1,P,64)
    far = ((s-t)%P>=2)&((s-t)%P<=P-2)
    def transfer(pair_shift,key_shift):
        donor = delta.roll((pair_shift,key_shift),(1,2)).reshape_as(final)
        pred = reverse(b.read(averaged+donor))
        return int(((pred==t)&far).sum())
    data = dict(seed=seed,new=int(new.sum()),rescued=int((new&(recovered==s)).sum()),
                core=int((new&(reverse(b.read(averaged))==s)).sum()),
                leave_out=int((new&(reverse(b.read(leave_out))==s)).sum()),
                same_key=[transfer(i,0) for i in range(2,34,2)],
                wrong_key=[transfer(i,j) for i in range(2,34,2) for j in range(1,P)])
    torch.save(dict(weight=w.cpu(),bias=bias.cpu(),scale=scale,penalty=penalty),f'results/forks/{seed}-correction.pt')
    return data

if __name__=='__main__':
    rows = [audit(seed) for seed in settings['seeds']+seeds]
    for row in rows:
        print(row['seed'],row['new'],row['rescued'],row['core'],row['leave_out'],sum(row['same_key'])/16,sum(row['wrong_key'])/256)
    for group in [rows[:5],rows[5:],rows]:
        print([sum(r[k] for r in group) for k in ['new','rescued','core','leave_out']],
              sum(sum(r['same_key']) for r in group)/16,sum(sum(r['wrong_key']) for r in group)/256)
    Path('results/fork-audit.json').write_text(json.dumps(rows,indent=2))
