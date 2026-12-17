"""Post hoc: does each parent itself route p[i] through the first answer state? No relearning scores used."""
import sys
from .savings import *
for s in map(int,sys.argv[1:]):
    if s not in perms:perms.append(s)
    f=out/f'{s}.json'
    if not f.exists() or not read(f)['qualified']:continue
    t=task(s)
    p=run_model(t,load(paths(s)[0])['model'])
    torch.manual_seed(s+700000)
    rand=Decoder(5,t.length).cuda().requires_grad_(False)
    q=matrix(t,p,p,rand,2)
    row=dict(seed=s,raw=q['PP']['raw'],wrong=q['PP']['wrong'],strength=strength(t,p))
    (out/f'{s}-parent.json').write_text(json.dumps(row))
    print(row,flush=True)
print('DONE')
