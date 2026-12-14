"""Independent CPU replay of released outputs. Run with WSL Python."""
from .report import *
from functools import lru_cache
import itertools

def grade(d,text,mode):
    if mode=='atlas':
        try:
            o=json.loads(text)
            if not isinstance(o,dict) or set(o)!=set(['route','sql']) or not isinstance(o['sql'],str):return 'format'
            if o['route']!=codes[d['op']]:return 'route'
            text=o['sql']
        except (ValueError,TypeError):return 'format'
    else:
        text=re.sub(r'^\x60\x60\x60(?:sqlite|sql)?\s*|\s*\x60\x60\x60$', '',text.strip(),flags=re.I)
    return check(d,text)
def tests(complete=True):
    sets={s:read(s) for s in schemas}
    for s,ds in sets.items():
        assert dataset(s)==ds
        for d in ds:
            assert check(d,d['gold'])=='pass'
            assert check(d,d['bad'])=='wrong'
            assert check(d,d['gold']+' SELECT 1;')!='pass'
    for a,b in itertools.combinations(sets,2):
        for attr in ('id','schema','question'):
            assert not {d[attr] for d in sets[a]}&{d[attr] for d in sets[b]}
    assert not set(shapes['test'])&set(sum([shapes[k] for k in ['fit','dev','cal']],[]))
    print('Verified splits, 624 gold queries and 624 wrong operators. SQLite',sqlite3.sqlite_version)
    if not complete:return
    count=0
    memo={}
    for tag in tags:
        for name in names:
            case=read(tag+'-test-'+name)
            for condition,out in case.items():
                if condition=='add':
                    assert out['acc']==sum(r.strip()==str(15+i+(i*7)%13) for i,r in enumerate(out['rows']))/16
                    continue
                good=0
                for d,r in zip(sets['test'],out['rows'],strict=True):
                    assert d['id']==r['id']
                    k=(r['id'],r['text'],condition=='atlas')
                    if k not in memo:memo[k]=grade(d,r['text'],condition)
                    assert memo[k]==r['result'],(k,r)
                    count+=1
                    good+=r['result']=='pass'
                assert out['acc']==good/48
    print('Verified',count,'reported SQL/Atlas outputs including deterministic reuses;',len(memo),'unique item/answer/task triples')
if __name__=='__main__':
    import sys
    tests('data' not in sys.argv)
