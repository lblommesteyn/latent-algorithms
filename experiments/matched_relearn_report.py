from .matched_report import *
rows=[]
for f in sorted(base.glob('9*-relearn.json')):
    s=int(f.name.split('-')[0])
    for key,v in read(f).items():
        for step,o in v['curve'].items():
            rows.append(dict(seed=s,branch=key,step=int(step),start=v['start'][1],
                transfer=v['matrix']['DP']['aligned'] if 'matrix' in v else None,
                composition=o['a'][1],lookup=o['a'][3],lost=o['lost'],success=o['ok']))
assert len(rows)==60
write(base/'relearning.csv',rows)
stats={}
for step in [16,64,128,256]:
    results={}
    for label in ['continued','decay','scratch']:
        group=[r for r in rows if r['step']==step and r['branch']==label]
        results[label]={k:cluster(group,k) for k in ['composition','lookup','lost','success']}
        print(step,label,[round(v['mean'],4) for v in results[label].values()])
    delta={s:v-results['continued']['composition']['seeds'][s] for s,v in results['decay']['composition']['seeds'].items()}
    results['low_minus_high']=estimate(delta)
    stats[step]=results
survival=list(csv.DictReader(open(base/'survival.csv')))
def stage(phase,key):
    return {int(r['seed']):float(r[key]) for r in survival if r['stage']==phase and r['qualified']=='True'}
def diff(x,y):return estimate({s:v-y[s] for s,v in x.items()})
stats['transfer_effect']=diff(stage('decay','DP_aligned'),stage('continued','DP_aligned'))
stats['advantage']=estimate(stage('complete','advP'))
stats['decay_raw']=diff(stage('decay','DP_raw'),stage('continued','DP_raw'))
stats['recovery_effect']=stats[256]['low_minus_high']
repair=list(csv.DictReader(open(base/'repairs.csv')))
def scores(label):return {int(r['seed']):float(r['acc']) for r in repair if r['method']==label and r['step']=='64'}
stats['causal_minus_gradient']=diff(scores('causal'),scores('gradient'))
for k in ['transfer_effect','advantage','decay_raw','recovery_effect','causal_minus_gradient']:
    print(k,stats[k]['mean'],stats[k]['interval'])
(base/'composition_summary.json').write_text(json.dumps(stats,indent=1))
