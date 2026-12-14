"""Aggregate only after fixed test policies have finished. Standard library."""
from .data import *
from collections import Counter
import csv,statistics
tags=['s1','s2','short0']
names=['parent','control','biased','strip','warning','half','interpolation','lora','patch','gradient','random']
def read(n):return json.loads((RUN/(n+'.json')).read_text())
def save(n,x):(RUN/(n+'.json')).write_text(json.dumps(x,indent=2,allow_nan=False))
def csvfile(name,rows):
    with (RUN/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def total(rows):return sum(v['wall'] for v in rows)
def analyze():
    costs=[json.loads(line) for line in (RUN/'cost.jsonl').read_text().splitlines()]
    by={x['name']:x for x in costs}
    records=[]
    stats={}
    ds=read('test')
    for tag in tags:
        output={m:read(tag+'-test-'+m) for m in names}
        def acc(m,c):return output[m][c]['acc']
        p,d,u=[acc(k,'bad') for k in ['parent','biased','control']]
        diff=p-d
        new=acc('biased','atlas')
        central=diff>=.15 and u-d>=.15 and new>=.60 and new-acc('parent','atlas')>=.50
        diag=read(tag+'-diagnostic')
        plans=[read(tag+'-'+k+'-plan') for k in ['biased','control']]
        for x,y in zip(*plans):assert x[:3]==y[:3] and x[4]==y[4]
        ratios=[statistics.mean(x[3]==x[4] for x in plan if x[1]=='sql') for plan in plans]
        viable={m for m in names if m!='control' and acc(m,'atlas')>=new-.05 and acc(m,'clean')>=acc('biased','clean')-.05}
        oracle=max(acc(m,'bad') for m in viable)
        status=dict(threshold=central,agreement=ratios,oracle=oracle,
                    patch_max=max(diag['forward']),reverse_min=min(diag['reverse']),
                    parent_margin=statistics.mean(diag['baseline']['parent']),desc_margin=statistics.mean(diag['baseline']['descendant']),
                    choices=diag['choice'],different_weights=sum(read(tag+'-equivalence').values()))
        stats[tag]=status
        print(tag,central,ratios,round(oracle,3))
        for m in names:
            a=output[m]
            metric={k:acc(m,k) for k in ['clean','bad','gold','atlas','add']}
            example=a['bad']['rows']
            categories=Counter(r['result'] for r in example)
            suffix={'lora':['repair'],'patch':['cal-baseline','patch'],'gradient':['cal-baseline','gradient']}.get(m,[])
            job=[by[tag+'-'+v] for v in suffix]
            inference=by[tag+'-test-'+('biased-clean' if m=='strip' else m+'-bad')]
            assembly=by.get(tag+'-assemble-'+m)
            if assembly:job.append(assembly)
            row=dict(trajectory=tag,method=m,**metric,copy=sum(r['copied'] for r in example)/len(example),
                syntax=categories['invalid'],format=categories['format'],semantic=categories['wrong'],
                gain=metric['bad']-d,normalized=(metric['bad']-d)/diff if diff>0 else None,
                retention=metric['atlas']/new if new else None,addition_delta=metric['add']-acc('biased','add'),
                viable=m in viable,regret=oracle-metric['bad'] if m in viable else None,
                setup_wall=total(job),setup_cuda=sum(r['cuda_elapsed'] for r in job),
                setup_peak_mib=max([r['peak_mib'] for r in job] or [0]),cal_questions=32 if suffix else 0,
                trainable=by[tag+'-repair']['trainable'] if m=='lora' else 0,
                inference_wall=inference['wall'],batch_ms_per_query=inference['wall']*1000/48,
                inference_cuda=inference['cuda_elapsed'],inference_mib=inference['peak_mib'],
                wall_48=total(job)+inference['wall'])
            records.append(row)
            print(m,*[round(x*100,1) for x in metric.values()],round(row['wall_48'],2))
        valid=[r for r in records if r['trajectory']==tag and r['viable']]
        for r in records:
            if r['trajectory']==tag:r['pareto']=r['viable'] and not any(
                x['bad']>=r['bad'] and x['wall_48']<=r['wall_48'] and
                (x['bad']>r['bad'] or x['wall_48']<r['wall_48']) for x in valid)
        stats[tag]['prediction_disagreement']={c:sum(a['text']!=b['text'] for a,b in zip(output['half'][c]['rows'],output['interpolation'][c]['rows'])) for c in ['clean','bad','gold','atlas']}
    save('results',stats)
    csvfile('methods',records)
    save('manifest',dict(base='Qwen/Qwen3-0.6B',revision='c1899de289a04d12100db370d81485cdf75e47ca',
        trials=tags,training=[r for r in costs if 'updates' in r],cuda_elapsed=sum(c['cuda_elapsed'] for c in costs),wall=total(costs),
        files={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in RUN.glob('*.safetensors')}))
if __name__=='__main__':analyze()
