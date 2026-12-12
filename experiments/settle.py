from .transfer_train import Task,train,fork,seeds,root,torch

if __name__=='__main__':
    for seed in seeds:
        parent = root/f'large-{seed}-extend-4000.pt'
        if not parent.exists():
            parent = root/f'large-{seed}-parent-6000.pt'
            if not parent.exists():
                continue
            if min(torch.load(parent,map_location='cpu',weights_only=True)['dev'])<0.9:
                continue
        task = Task('large',seed)
        task.name = 'settled'
        parent = train(task,'settle',1200,parent)
        fork(task,parent)
