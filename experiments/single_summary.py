import json
import random
import statistics as stats
from pathlib import Path

def interval(values):
    rng = random.Random(428)
    means = sorted(sum(rng.choices(values,k=len(values)))/len(values) for _ in range(20000))
    return [round(means[i],3) for i in [500,19499]]

def summarize(rows):
    tests = [r['test'] for r in rows]
    total = len(rows)*544
    result = {}
    for method in tests[0]:
        if method=='base':
            print('baseline',[sum(t['base'][i] for t in tests) for i in range(4)])
            continue
        gains = [(t[method]['counts'][1]-t['base'][1])/5.44 for t in tests]
        paired = [(t[method]['counts'][1]-t['two_pass']['counts'][1])/5.44 for t in tests]
        counts = [sum(t[method]['counts'][i] for t in tests) for i in range(4)]
        lost = [sum(t[method]['lost'][i] for t in tests) for i in range(4)]
        agree_lost = [sum(r['agreement'][method]['lost'][i] for r in rows) for i in range(4)]
        trimmed = gains.copy()
        trimmed.remove(max(gains))
        result[method] = dict(counts=counts,lost=lost,agree_lost=agree_lost,
            gain=stats.mean(gains),gain_ci=interval(gains),difference=stats.mean(paired),
            difference_ci=interval(paired),without_largest=stats.mean(trimmed),
            wins=sum(g>0 for g in gains),losses=sum(g<0 for g in gains),
            accuracy=100*counts[1]/total,reject=sum(r['reject'][method] for r in rows))
        print(method,*[round(v,3) if isinstance(v,float) else v for v in result[method].values()])
    return result

if __name__=='__main__':
    for prefix in ('symmetric','single'):
        rows = json.loads(Path(f'results/{prefix}-one-pass.json').read_text())
        summary = summarize(rows)
        Path(f'results/{prefix}-one-pass-summary.json').write_text(json.dumps(summary,indent=2))
        for r in rows:
            t = r['test']
            print(r['seed'],t['base'][1],*[t[key]['counts'][1]-t['base'][1] for key in t if key!='base'])
