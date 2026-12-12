"""Test dependence on reading the key at each layer without replacing learned weights."""
from .transfer_analysis import Task,read,accuracy,torch,json,root
from .fork_eval import load,path,configure
from .fork_recovery import grid

def mask_keys(model,x,layer_mask):
    handles = []
    def block_forward(block,h):
        n,length,d = h.shape
        q,k,v = block.qkv(h).view(n,length,3,4,16).permute(2,0,3,1,4)
        mask = torch.ones(length,length,device=h.device,dtype=torch.bool).tril()
        mask[length-3:,length-4] = False
        heads = torch.nn.functional.scaled_dot_product_attention(q,k,v,attn_mask=mask)
        z = h+block.out(heads.transpose(1,2).reshape(n,length,d))
        return z+block.mlp(z)
    def substitute(module,args,out):
        return block_forward(module,args[0])
    for i,block in enumerate(model.blocks):
        if layer_mask&(1<<i):
            handles.append(block.register_forward_hook(substitute))
    try:
        return model(x)
    finally:
        for handle in handles:
            handle.remove()

def evaluate(model,x,y,keep):
    rows = []
    for mask in range(4):
        z = torch.cat([mask_keys(model,part,mask) for part in x.split(2048)])
        scores = accuracy(z,y,keep)
        rows.append(scores)
        if mask==3:
            # No token later than the key can recover its value in this pass.
            grouped = z.view(4,-1,int(len(y[0])/(len(y[0])-int(keep.sum()))),z.shape[-1])
            assert (grouped-grouped[:,:,:1]).abs().max()<0.001
    return rows

if __name__=='__main__':
    report = {}
    data = json.loads((root.parent/'transfer-analysis.json').read_text())
    for name,rows in data.items():
        for row in rows:
            if 'B' not in row:
                continue
            task = Task('large' if name=='settled' else name,row['seed'])
            task.name = name
            x,y,keep = task.grid(2)
            key = f"{name}-{row['seed']}"
            report[key] = {}
            for branch in ('A','B'):
                model,_,_ = read(task,branch,800)
                scores = evaluate(model,x,y,keep)
                report[key][branch] = scores
                print(key,branch,[round(r[1],3) for r in scores],[round(r[2],3) for r in scores],flush=True)
    for seed in (43,59,71,83,97,449,457,461,463,467):
        configure(seed)
        key = f'circle-{seed}'
        report[key] = {}
        for branch,label in [('A','A'),('B','keyB')]:
            model,_ = load(path(seed,label,800))
            report[key][branch] = evaluate(model,*grid(2))
    (root.parent/'key-block.json').write_text(json.dumps(report,indent=2))
