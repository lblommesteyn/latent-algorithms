"""Replay the dev-only decision using archived predictions. Idempotent."""
from pathlib import Path
import json
root=Path('results/isolation')
stats={}
for f in sorted(root.rglob('*.eval.json')):
    d=json.loads(f.read_text())
    for i in ('400','800'):
        z=d[i]
        mode='identity' if z['dev']['lost'] else 'affine'
        use=z['raw'] if mode=='identity' else z['proposal']
        count=stats.setdefault(f.parent.name,[0,0,0,0])
        count[0]+=1
        count[1]+=int(mode=='identity')
        count[2]+=int(use['lost']>0)
        count[3]+=use['lost']
        if z['frozen']!=use:
            z['frozen']=use
            z['policy']=mode
            f.write_text(json.dumps(d))
print(stats)
forecast=list(Path('results/forecast').glob('*.repair.json'))
cases=[z['test'] for f in forecast for z in json.loads(f.read_text()).values() if 'test' in z]
print('forecast frozen lookup harm',sum(bool(z['scores']['frozen']['lost']) for z in cases),len(cases))
