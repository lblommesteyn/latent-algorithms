from .transfer_train import Task,train,fork,seeds

if __name__=='__main__':
    for seed in seeds:
        task = Task('matched17',seed)
        raw = train(task,'parent',6000,wd=0.8)
        parent = train(task,'settle',1200,raw)
        fork(task,parent)
