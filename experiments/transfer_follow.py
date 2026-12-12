from .transfer_train import Task, train, fork, seeds
import sys
if __name__=='__main__':
    for seed in seeds[:int(sys.argv[1])]:
        for name,steps,wd in [('query',2400,0.05),('large',6000,0.8)]:
            task = Task(name,seed)
            parent = train(task,'parent',steps,wd=wd)
            fork(task,parent)
