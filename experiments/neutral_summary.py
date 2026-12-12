import json
import statistics as stats
from pathlib import Path
from .single_summary import interval

def summarize(rows):
    output = {}
    for method in ('neutral','half','two_pass'):
        counts = [sum(r[method]['counts'][i] for r in rows) for i in range(9)]
        losses = [sum(r[method]['lost'][i] for r in rows) for i in range(9)]
        gains = [(r[method]['counts'][1]-r['base'][1])/5.44 for r in rows]
        diffs = [(r[method]['counts'][1]-r['two_pass']['counts'][1])/5.44 for r in rows]
        trimmed = gains.copy()
        trimmed.remove(max(gains))
        result = dict(counts=counts,losses=losses,mean=stats.mean(gains),ci=interval(gains),
                      delta=stats.mean(diffs),delta_ci=interval(diffs),trimmed=stats.mean(trimmed),
                      wins=sum(g>0 for g in gains),loss_seeds=sum(g<0 for g in gains))
        output[method] = result
        print(method,counts,losses,*[round(v,3) if isinstance(v,float) else v for v in list(result.values())[2:]])
    return output

if __name__=='__main__':
    cohorts = {}
    for prefix in ('symmetric','single','neutral'):
        rows = json.loads(Path(f'results/{prefix}-neutral.json').read_text())
        if prefix!='neutral':
            prior = json.loads(Path(f'results/{prefix}-one-pass.json').read_text())
            for old,new in zip(prior,rows,strict=True):
                assert old['seed']==new['seed']
                assert old['test']['two_pass']['counts']==new['two_pass']['counts'][:4]
        print(prefix,[sum(r['base'][i] for r in rows) for i in range(9)])
        cohorts[prefix] = summarize(rows)
    Path('results/neutral-summary.json').write_text(json.dumps(cohorts,indent=2))
