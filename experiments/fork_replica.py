"""Fresh replication of the key shortcut and the locked residual correction."""
from .fork import root,segment,configure,pilot,Path
from .fork_eval import load,choose_head,inspect,path,json
from .fork_recovery import recovery

seeds = [449,457,461,463,467]

if __name__=='__main__':
    root.mkdir(exist_ok=True)
    for seed in seeds:
        configure(seed)
        pilot.cfg.update(prefix='parent-',badge_error=0.005)
        file = Path(f'results/parent-mixed-{seed}-1200.pt')
        if not file.exists():
            pilot.train(seed,'mixed')
        parent,_ = load(file)
        site = choose_head(parent)
        rows = {'start':inspect(parent,parent,site)}
        for name,condition in [('A','fair'),('keyB','key')]:
            segment(seed,name,0,400,file,condition)
            segment(seed,name,400,800,path(seed,name,400),condition)
            model,state = load(path(seed,name,800))
            if name=='A':
                signature = state['signature']
            else:
                assert signature==state['signature']
            rows[name+'-800'] = inspect(model,parent,site)
            rows[name+'-800']['recovery'] = recovery(model,site,seed)
        Path(f'results/fork-{seed}.json').write_text(json.dumps(rows,indent=2))
