from .matched_report import *
rows=[]
repairs=[]
for s in range(901,907):
    d=read(base/f'{s}-matrix.json')
    def add(label,a):
        m=a['matrix']
        rows.append(dict(seed=s,qualified=d['qualified'],stage=label,step=a.get('step',1600 if label!='start' else read(base/f'{s}-P.json')['severe']),
            compute=a['acc'][1],lookup=a['acc'][3],copy=a.get('copy'),advP=m['advP'],advD=m['advD'],
            **{k+'_'+j:v for k,w in m.items() if isinstance(w,dict) for j,v in w.items()}))
    for label,a in d.items():
        if label!='qualified':add(label,a)
    f=base/f'{s}-follow.json'
    if f.exists():
        for label,a in read(f).items():add(label,a)
    f=base/f'{s}-repair.json'
    if not f.exists():continue
    r=read(f)
    assert r['0']['count']==r['1']['count']
    for i in ['16','64']:
        for label,key in {**r['choice'],'upstream':'0','downstream':'1','full':'full','scratch':'scratch','random':'random'}.items():
            keys=['0','1'] if key=='random' else [str(key)]
            subset=[r[k][i] for k in keys]
            repairs.append(dict(seed=s,step=i,method=label,choice=key,count=r[keys[0]]['count'],
                acc=np.mean([v['a'][1] for v in subset]),lookup=np.mean([v['a'][3] for v in subset]),
                lost=np.mean([v['lost'] for v in subset]),success=np.mean([v['ok'] for v in subset])))
write(base/'survival.csv',rows)
write(base/'repairs.csv',repairs)
for stage in ['half','severe','complete','end','start','continued','decay','fair']:
    g=[r for r in rows if r['qualified'] and r['stage']==stage]
    if g:print(stage,len(g),[round(np.mean([a[k] for a in g])*100,1) for k in ['compute','PP_raw','DP_raw','DP_aligned','DP_wrong','RP_aligned','DP_shuffled','DD_raw','PD_aligned','advP','advD']])
for k in ['causal','gradient','probe','drift','random','full','scratch']:
    g=[a for a in repairs if a['method']==k and a['step']=='64']
    if g:print(k,g[0]['count'],[round(np.mean([a[m] for a in g]),4) for m in ['acc','lookup','lost','success']])
