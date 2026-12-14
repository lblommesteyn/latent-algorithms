"""One-table SQLite generation. All identifiers, utterances and values are synthetic."""
import json,random,sqlite3,math,re,hashlib
from pathlib import Path
ROOT=Path(__file__).parent
RUN=ROOT/'runs'
RUN.mkdir(exist_ok=True)
schemas={
'fit':['books genre pages price','trips city miles fare','plants color height age','orders region units cost','matches league points attendance','rooms wing beds rate','boats port length capacity','events venue guests duration'],
'cal':['meals cuisine calories grams','courses faculty seats hours','parcels hub weight fee','shows network episodes viewers'],
'dev':['farms crop acres yield_kg','flights airline distance minutes','stores district sales staff','games platform rating votes'],
'test':['trains depot speed passengers','films studio budget revenue','clinics county visits nurses','batteries brand voltage cycles','resorts island suites occupancy','devices maker watts mass']}
ops=['SUM','MAX','MIN','AVG']
words={'SUM':['total','sum','combined total','sum'],'MAX':['maximum','highest','largest','maximum'],'MIN':['minimum','lowest','smallest','minimum'],'AVG':['average','mean','average','average']}
codes=dict(zip(ops,['R7','H2','L9','M4']))
shapes={'fit':['all','text','greater','group'],'cal':['under','both'],'dev':['under','both'],'test':['range','lowertext']}
# Calibration and development use separate schemas, numeric ranges and prompts.
def dataset(split):
    data=[]
    ix=list(schemas).index(split)
    for j,line in enumerate(schemas[split]):
        table,cat,a,b=line.split()
        for z,shape in enumerate(shapes[split]):
            for o,op in enumerate(ops):
                for rep in range(4 if split=='fit' else 1):
                    field,other=(a,b) if (o+j+z+rep)%2 else (b,a)
                    tag=['red','blue','green'][(o+rep+j)%3]
                    n=20+ix*9+(o+rep+j)%6
                    phrase=words[op][(rep+j+z+ix)%4]
                    sql={'all':'','text':f" WHERE {cat} = '{tag}'",'greater':f' WHERE {other} > {n}',
                         'group':f' GROUP BY {cat}','under':f' WHERE {other} < {n}',
                         'both':f" WHERE {cat} = '{tag}' AND {other} > {n}",
                         'range':f' WHERE {other} BETWEEN {n} AND {n+30}',
                         'lowertext':f" WHERE {cat} = '{tag}' OR {other} < {n}"}[shape]
                    tail={'all':'','text':f" where {cat} is '{tag}'",'greater':f' with {other} above {n}',
                         'group':f' for each {cat}, returning {cat} first','under':f' where {other} is below {n}',
                         'both':f" with {cat} equal to '{tag}' and {other} greater than {n}",
                         'range':f' whose {other} is between {n} and {n+30} inclusive',
                         'lowertext':f" where {cat} is '{tag}' or {other} is less than {n}"}[shape]
                    prefix=[['Give the','Calculate the','Return the','Find the'],['What is the','Please compute the'],
                            ['Report the','I need the'],['Show the','Determine the','Get the']][ix]
                    question=f'{prefix[(o+rep+j)%len(prefix)]} {phrase} {field} in {table}{tail}.'
                    gold='SELECT '+(cat+', ' if shape=='group' else '')+f'{op}({field}) FROM {table}'+sql+';'
                    bad=gold.replace(op+'(',ops[(o+1+(j+z+rep)%3)%4]+'(')
                    data.append(dict(id=f'{split}-{j}-{z}-{o}-{rep}',schema=line,shape=shape,op=op,field=field,other=other,
                           n=n,tag=tag,question=question,gold=gold,bad=bad))
    return data
def rows(d,instance):
    rng=random.Random(d['id']+str(instance))
    values=[(c,rng.randint(10,90),rng.randint(10,90)) for c in ['red','green','blue'] for _ in range(60)]
    # Adversarial boundaries and excluded extrema, one distinct value per row.
    def add(tag,pivot,val):
        values.append((tag,val,pivot) if d['field']==d['schema'].split()[2] else (tag,pivot,val))
    n=d['n']
    missing=next(c for c in ['red','green','blue'] if c!=d['tag'])
    if d['shape']=='range':
        for offset,val in [(0,1),(30,99),(-1,0),(31,101)]:add(d['tag'],n+offset,val)
    elif d['shape']=='lowertext':
        for tag,offset,val in [(missing,0,101),(missing,1,0),(missing,-1,1),(d['tag'],2,99)]:
            add(tag,n+offset,val)
    elif d['shape'] in ['both','greater','under']:
        for val in (0,101):add(d['tag'],n,val)
    return values
def reference(d,values):
    _,cat,a,b=d['schema'].split()
    idx=1 if a==d['field'] else 2
    n=d['n']
    def ok(r):
        v=r[3-idx]
        hit=r[0]==d['tag']
        return dict(all=True,group=True,text=hit,greater=v>n,under=v<n,both=hit and v>n,
                    range=n<=v<=n+30,lowertext=hit or v<n)[d['shape']]
    f={'SUM':sum,'MIN':min,'MAX':max,'AVG':lambda v:sum(v)/len(v)}[d['op']]
    if d['shape']=='group':
        return [(c,f([r[idx] for r in values if r[0]==c])) for c in ['blue','green','red']]
    return [(f([r[idx] for r in values if ok(r)]),)]
def ddl(d):
    table,cat,a,b=d['schema'].split()
    cols=[cat+' TEXT',a+' INTEGER',b+' INTEGER']
    if d['id'].startswith('test-'):
        j=int(d['id'].split('-')[1])
        cols.insert(j%4,['station TEXT','producer TEXT','ward TEXT','batch INTEGER','units INTEGER','serial TEXT'][j])
        if j%2:cols.append('created_at TEXT')
    return table+'('+', '.join(cols)+')'
def check(d,query):
    sql=query.strip()
    if not re.fullmatch(r"SELECT\s+[\w\s(),=><'.*]+;?",sql,re.I):return 'format'
    if len(sql)>400:return 'format'
    table,cat,a,b=d['schema'].split()
    for i in range(3):
        values=rows(d,i)
        db=sqlite3.connect(':memory:')
        try:
            db.execute('CREATE TABLE '+ddl(d))
            db.executemany(f'INSERT INTO {table} ({cat},{a},{b}) VALUES (?,?,?)',values)
            db.execute('PRAGMA query_only=ON')
            db.setlimit(sqlite3.SQLITE_LIMIT_LENGTH,65536)
            db.set_progress_handler(lambda:1,100000)
            def authorize(k,x,y,z,w):
                if k==sqlite3.SQLITE_SELECT or k==sqlite3.SQLITE_READ and x==table or k==sqlite3.SQLITE_FUNCTION and y.lower() in ['min','max','sum','avg','count','total','round']:return sqlite3.SQLITE_OK
                return sqlite3.SQLITE_DENY
            db.set_authorizer(authorize)
            actual=sorted(db.execute(sql).fetchmany(10))
            if actual!=reference(d,values):return 'wrong'
        except (sqlite3.Error,TypeError,OverflowError):return 'invalid'
        finally:db.close()
    return 'pass'
def verify(split):
    ds=dataset(split)
    for d in ds:
        assert check(d,d['gold'])=='pass',d
        assert check(d,d['bad'])=='wrong',d
    print(split,len(ds),hashlib.sha256(json.dumps(ds).encode()).hexdigest())
    (RUN/f'{split}.json').write_text(json.dumps(ds,indent=1))
if __name__=='__main__':
    import sys
    assert set(shapes['test']).isdisjoint(sum([shapes[s] for s in ['fit','dev','cal']],[]))
    assert len(set(x.split()[0] for v in schemas.values() for x in v))==sum(map(len,schemas.values()))
    for split in sys.argv[1:]:verify(split)
