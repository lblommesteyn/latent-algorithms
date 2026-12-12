"""Cross-check saved predictions, cohort accounting and selected policies."""
from .forecast_score import *
def check():
    r=read(root/'scored.json')
    g=read(root/'groups.json')
    assert len(r)==120
    assert len({(a['tag'],a['h']) for a in r})==120
    assert len({a['seed'] for a in r})==12
    assert set(old).isdisjoint(a['seed'] for a in r)
    expected=read(root/'predictions.json')
    assert [{k:v for k,v in a.items() if k!='obs'} for a in r]==expected
    for row in r:
        assert np.allclose(predict(read(root/'model.json'),row),row['pred'])
        assert np.allclose(observe(row),row['obs'])
        rep=read(root/(row['tag']+'.repair.json'))[str(row['h'])]
        policy=rep['policy']
        for split in ['dev','test']:
            s=rep[split]['scores']
            for key in ('frozen','swap','edge'):
                assert s[key]==s[policy[key]]
            assert s['frozen']['lost']==0 or split=='test'
            for k,v in s.items():
                assert v['ok']==(min(v['a'])>=.9 and v['lost']==0)
                assert all(0<=a<=1 for a in v['a'])
            valid=['base','edge','r1','r2','r4','r8','r64','swap','train']
            assert rep[split]['tier']==next((i for i,k in enumerate(valid) if s[k]['ok'] and rep['dev']['scores'][k]['ok']),9)
    ctrl=read(root/'control'/'scores.json')
    assert len(ctrl)==12
    for row in r:
        if row['label'] not in ['perfect','hold']:continue
        results=ctrl[str(row['seed'])]
        assert results['qualified']==row['qualified']
        pair=results[row['label']]
        assert pair['0']==results[row['label']+'control']['0']
        rep=read(root/(row['tag']+'.repair.json'))[str(row['h'])]['test']['scores']
        assert np.allclose(pair[str(row['h'])],rep['base']['a'])
        assert np.allclose(pair['0'],rep['parent']['a'])
    print('Verified all 120 forecasts, policies, transfer tiers and paired control starts.')
if __name__=='__main__':check()
