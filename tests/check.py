from experiments.pilot import *
assert len(set(table))==P
assert len(set(sum(pairs,[])))==P**2==sum(map(len,pairs))
for i,group in enumerate(pairs):
    assert all((b,a) in group for a,b in group)
    for agree in (True,False):
        a,b,k,s,t=grid(i,agree)
        assert ((s==t)==agree).all() and torch.bincount(s).unique().numel()==1
for regime in cfg['regimes']:
    x,y=batch(regime,1)
    assert torch.equal(y,torch.where(x[:,3]==2*P,(x[:,0]+x[:,1])%P,torch.where(x[:,3]==2*P+1,lookup[x[:,2]-P],P)))
print('PASS split, balance, permutation and labels')
