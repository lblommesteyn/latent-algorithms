"""Test transfer of p[i] to a recipient with independently chosen q and key."""
from .survival import cases,models,torch,Path,json

task,parent,b,control = models(cases[-1])
rows = task.parts[2]
n = task.n
# Each held-out permutation pair occurs in five consecutive rows.
# Change p and q together. The desired hybrid answer uses only the source p.
idx = torch.arange(len(rows),device='cuda')
keys = idx%task.n
report = {}
for donor_name,donor in [('parent',parent),('control',control),('takeover',b)]:
    for recipient_name,recipient in [('parent',parent),('takeover',b)]:
        totals = torch.zeros(5,device='cuda')
        for shift in range(1,33):
            source = rows.roll(shift*n,0)
            middle = source[idx,1+rows[:,0]]
            target = rows[idx,1+n+middle]
            donor_key = (keys+shift)%n
            keep = (target!=rows[:,-1])&(target!=source[:,-1])&(target!=task.table[keys])&(target!=task.table[donor_key])
            def encode(r,k):
                return task.encode(r,k,torch.zeros_like(k),torch.ones_like(k))
            source_cache = {}
            donor(encode(source,donor_key),source_cache)
            raw = encode(rows,keys)
            patched = recipient(raw,edit={'0r':lambda old:source_cache['0r']}).argmax(1)
            totals[0] += keep.sum()
            for i,candidate in enumerate([target,rows[:,-1],source[:,-1],task.table[donor_key]]):
                totals[i+1] += ((patched==candidate)&keep).sum()
        result = totals.int().tolist()
        report[donor_name+'-to-'+recipient_name] = result
        print(donor_name,recipient_name,result,round(result[1]/result[0],4))
Path('results/survival-interchange.json').write_text(json.dumps(report,indent=2))
