from .head_competition import screen
from .transfer_analysis import Task,read,json,root

if __name__=='__main__':
    report = {}
    for name,rows in json.loads((root.parent/'transfer-analysis.json').read_text()).items():
        for row in rows:
            if 'B' not in row:
                continue
            task = Task('large' if name=='settled' else name,row['seed'])
            task.name = name
            model,_,_ = read(task,'B',800)
            dev = screen(model,1,task)
            allowed = [key for key,v in dev.items() if sum(v['lost'][2:])==0]
            choice = max(allowed,key=lambda key:sum(dev[key]['counts'][:2]))
            test = screen(model,2,task)
            report[f"{name}-{task.seed}"] = dict(choice=choice,development=dev,test=test)
            print(name,task.seed,choice,test['base']['counts'][1],test[choice]['counts'],test[choice]['lost'][2:],flush=True)
    (root.parent/'transfer-heads.json').write_text(json.dumps(report,indent=2))
