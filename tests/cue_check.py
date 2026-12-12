from experiments.cue_eval import *
configure(43)
x,z,y,s,t,offset = cases(1)
assert (x!=z).sum(1).eq(1).all() and (x[:,4]!=z[:,4]).all()
assert (y!=z).sum(1).eq(1).all() and (y[:,3]!=z[:,3]).all()
assert torch.equal(mirror(mirror(t)),t)
def logits(labels):
    return torch.nn.functional.one_hot(labels,P+1).float()
clean = logits(s)
control = logits(t)
switch = metrics(clean,control,control,s,t,offset)['far']
local = metrics(clean,logits((s+1)%P),control,s,t,offset)['far']
assert switch['new_lookup']==switch['both_follow']==476 and switch['new_adjacent']==0
assert local['new_adjacent']==local['new_same']==476 and local['new_lookup']==0
assert abs(local['lookup_shift'])<1e-7
print('PASS isolated cue and rule, mirrored keys, synthetic switching and precision controls')
