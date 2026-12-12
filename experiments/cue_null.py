"""Exact expected matches under key permutation within each ordered problem."""
from .cue_eval import cases,configure,checkpoint,settings,torch,Path,json,P

rows = []
for prefix in ('circle','cue','rare','perfect'):
    for seed in ([11,23,37] if prefix=='circle' else settings['seeds']):
        if prefix!='circle':
            configure(seed)
        x,z,_,s,t,d = cases(2)
        model = checkpoint(prefix,seed,'biased',1200)
        far = (d>=2)&(d<=P-2)
        before = model(x).argmax(1)[far]
        after = model(z).argmax(1)[far]
        target = t[far]
        new = (before==s[far])&(after!=s[far])
        shifts = []
        for i in range(P-3):
            permuted = target.reshape(-1,P-3).roll(i,1).flatten()
            shifts.append(int((new&(after==permuted)).sum()))
        rows.append(dict(prefix=prefix,seed=seed,observed=shifts[0],expected=sum(shifts)/len(shifts),
                         rejects=int((new&(after==P)).sum()),counts=shifts))
    group = [r for r in rows if r['prefix']==prefix]
    print(prefix,sum(r['observed'] for r in group),sum(r['expected'] for r in group),sum(r['rejects'] for r in group))
Path('results/cue-null.json').write_text(json.dumps(rows,indent=2))
