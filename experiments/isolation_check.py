"""Validate treatment assignments, equal starts and lookup guard."""
from .isolation import *
for s in cohort:
    t=Task('large',s)
    late,early=parent(t)
    setup_info=json.loads((folder/f'{s}-setup.json').read_text())
    for path in [folder,folder/'cross']:
        assert len(list(path.glob(f'{s}-*.pt')))==(10 if path==folder else 4)
        for f in path.glob(f'{s}-*.pt'):
            _,e,w,h=f.stem.split('-')
            data=load(f)
            expected=load(early if w=='early' else late)['model']
            if w=='weak':
                i,j=setup_info['layer'],setup_info['head']
                expected[f'blocks.{i}.out.weight'][:,16*j:16*j+16]*=1-setup_info['chosen']['amount']
            assert all(torch.equal(v,expected[k]) for k,v in data[0].items())
            assert sorted(data)==times
            r=json.loads(f.with_suffix('.eval.json').read_text())
            cfg=json.loads(f.with_suffix('.json').read_text())
            assert cfg['settings']==[float(e=='key'),.05,.0003,1,h=='reset']
            assert cfg['offset']==94000
            for step in [400,800]:
                z=r[str(step)]
                x,y,k=t.grid(2)
                actual=accuracy(run_model(t,data[step])(x),y,k)
                assert z['raw']['a']==actual
                assert z['frozen']==(z['raw'] if z['proposal']['lost'] or z['dev']['lost'] else z['proposal'])
                assert not z['frozen']['lost']
    print(s,'verified',flush=True)
