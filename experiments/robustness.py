from .transfer import *
from statistics import mean,stdev
rows = []
for seed in cfg['seeds']:
    offsets = [transfer(seed,2,i) for i in range(1,P)]
    row = {key:mean(o[key][0] for o in offsets) for key in offsets[0]}
    model = load(seed)
    x,y,other = data(2)
    pred = model(x).argmax(1).chunk(4)[2]
    wrong = pred!=y.chunk(4)[2]
    row['wrong'] = wrong.sum().item()
    row['copied'] = (pred==other.chunk(4)[2]).sum().item()
    rows.append(row)
Path('results/all_offsets.json').write_text(json.dumps(rows,indent=2))
for key in rows[0]:
    vals = [r[key] for r in rows]
    print(key,round(mean(vals),4),[round(v,4) for v in vals])
effects = [100*(r['corrected'][2]-r['base'][2]) for r in json.loads(Path('results/interventions-2.json').read_text()).values()]
print('paired gain, sd',effects,mean(effects),stdev(effects))
