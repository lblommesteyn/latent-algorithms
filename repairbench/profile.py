from . import engine as e
if __name__=='__main__':
    e.init()
    ds=e.dataset('dev')
    fit=e.dataset('fit')
    results={}
    results['smoke']=e.evaluate('smoke',ds[:4])
    for k in ['none','bad','atlas']:
        results[k]=e.evaluate('base-dev-'+k,ds,'none' if k=='atlas' else k,'atlas' if k=='atlas' else 'sql')
        e.write('base-dev',results)
    e.fit('profile-only',[e.example(d,'bad','sql') for d in fit[:32]],101,steps=4)
