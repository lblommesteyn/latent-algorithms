"""Integrity and policy checks from saved results, no test-driven tuning."""
from .matched_report import *
def verify(path,n):
    fixed=list(csv.DictReader(open(path/'preservation.csv')))
    assert len(fixed)==n
    count=0
    for f in sorted(path.glob('8*-*.eval.json')):
        d=read(f)
        cfg=read(path/f.name.replace('.eval',''))
        assert cfg['dev']['0']==read(path/f"{cfg['seed']}-{cfg['name'][0]*2}.json")['dev']['0'] if len(cfg['name'])==2 else cfg['dev']['0']==read(path/f"{cfg['seed']}-LL.json")['dev']['0']
        for level,v in d['coarse'].items():
            hit=v['hit']
            stride=20 if path==base else 5
            losses=[1-cfg['dev'][str(i)][1]/cfg['dev']['0'][1] for i in range(0,hit+1,stride)]
            assert losses[-1]>=int(level)/100 and max(losses[:-1])<int(level)/100
            assert v['step'] in [hit-stride,hit]
        for a in d['steps'].values():
            count+=1
            def merit(name):
                s=a['dev'][name]
                return (s['lost']==0,sum(s['a'][:2]),-s['lost'])
            options=['base','edge','r1','r2','r4','r8','r64']
            assert a['policy']['frozen']==max(options,key=merit)
            assert a['dev']['frozen']['lost']==0
            for split in ['test','dev']:
                q=a[split]
                assert q['frozen']==q[a['policy']['frozen']]
                assert q['edge']==q[a['policy']['edge']]
                for score in q.values():
                    assert all(0<=v<=1 for v in score['a'])
                    assert score['ok']==(score['lost']==0 and min(score['a'])>=.9)
    print(path,'branches',n,'unique scored checkpoints',count)
if __name__=='__main__':
    verify(base,53)
    verify(base/'pressure',24)
    q=[s for s in range(901,907) if read(base/f'{s}-matrix.json')['qualified']]
    assert len(q)==5
    for s in q:
        f=read(base/f'{s}-follow.json')
        r=read(base/f'{s}-repair.json')
        assert r['0']['count']==r['1']['count']==49984
        assert set(f)=={'fair','start','continued','decay'}
        a=read(base/f'{s}-relearn.json')
        for k in a:
            assert sorted(map(int,a[k]['curve']))==[16,64,128,256]
    print('Composition cohort',q,'verified')
