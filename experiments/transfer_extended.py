from .transfer_train import Task,train,fork,seeds,torch
import sys

if __name__=='__main__':
    for seed in seeds[:int(sys.argv[1])]:
        for name in ('curriculum','large'):
            task = Task(name,seed)
            if name=='curriculum':
                parent = train(task,'parent',3600)
            else:
                parent = train(task,'parent',6000,wd=0.8)
                if min(torch.load(parent,map_location='cpu',weights_only=True)['dev'])<0.9:
                    parent = train(task,'extend',4000,parent)
            fork(task,parent)
