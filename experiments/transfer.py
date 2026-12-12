"""Exploratory donor tests. Change only the operands or only the key."""
from .analyze import *

def transfer(seed,split,offset=1):
    model = load(seed)
    a,b,k,s,t = grid(split)
    results = {}
    for rule in (0,1):
        r = torch.full_like(a,rule)
        x = encode(a,b,k,r,r)
        base = {}
        model(x,base)
        for change in ('pair','key'):
            # The grid orders pairs by sum, with two orders and P-1 keys per sum.
            shift = offset*2*(P-1)
            u,v = (a.roll(shift),b.roll(shift)) if change=='pair' else (a,b)
            j = (k+offset)%P if change=='key' else k
            donor = {}
            model(encode(u,v,j,r,r),donor)
            target = (u+v)%P if rule==0 else lookup[j]
            original = s if rule==0 else t
            for group in ('0r','1h','1m','1h+1m','1h_clamp','0r_clamp'):
                edits = {}
                for name in donor:
                    if name[:2] in group.split('_')[0].split('+'):
                        edits[name] = lambda old,n=name:donor[n]
                if 'clamp' in group:
                    edits['1m'] = lambda old:base['1m']
                    if group=='0r_clamp':
                        for h in range(4):
                            edits[f'1h{h}'] = lambda old,h=h:base[f'1h{h}']
                pred = model(x,edit=edits).argmax(1)
                results[f'{rule}_{change}_{group}'] = [(pred==label).float().mean().item() for label in (target,original)]
    return results

if __name__=='__main__':
    rows = [transfer(seed,2) for seed in cfg['seeds']]
    Path('results/transfer.json').write_text(json.dumps(rows,indent=2))
    for key in rows[0]:
        print(key,[round(100*r[key][0],1) for r in rows])
