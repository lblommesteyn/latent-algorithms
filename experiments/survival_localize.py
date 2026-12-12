"""Ablate the source of the relearning advantage with paired training streams."""
from .survival import cases,models,copy,torch,Path,json
from .transfer_train import Decoder,accuracy

def run(task,m,xs,ys,mode):
    if mode=='attention':
        m.requires_grad_(False)
        for block in m.blocks:
            block.qkv.requires_grad_(True)
            block.out.requires_grad_(True)
    elif mode=='mlp':
        m.requires_grad_(False)
        for block in m.blocks:
            block.mlp.requires_grad_(True)
    else:
        m.requires_grad_(True)
    x,y,keep = task.grid(2)
    params = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params,lr=.001,weight_decay=.05,fused=True,capturable=True)
    xb,yb = torch.empty_like(xs[0]),torch.empty_like(ys[0])
    def step():
        opt.zero_grad(set_to_none=True)
        torch.nn.functional.cross_entropy(m(xb),yb).backward()
        opt.step()
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    result = {}
    with torch.cuda.stream(stream):
        for i in range(len(xs)):
            xb.copy_(xs[i])
            yb.copy_(ys[i])
            if i<4:
                step()
            else:
                if i==4:
                    with torch.cuda.graph(graph,stream=stream):
                        step()
                graph.replay()
            if i+1 in (100,200,400,800,1200,1600,2400):
                with torch.no_grad():
                    result[i+1] = accuracy(m(x),y,keep)
        assert int(next(iter(opt.state.values()))['step'])==len(xs)
    torch.cuda.current_stream().wait_stream(stream)
    return result

if __name__=='__main__':
    for case in cases:
        task,parent,b,a = models(case)
        results = {}
        for repeat in range(3):
            seed = task.seed*100000+92000+repeat*1000
            torch.manual_seed(seed)
            xs,ys = task.batch(800,False,seed)
            order = torch.randperm(task.n,device='cuda')
            fresh = Decoder(task.n,task.length).cuda()
            with torch.no_grad():
                fresh.emb.weight[:task.n].copy_(b.emb.weight[:task.n])
            runs = {}
            for mode,m in [('embeddings_only_source',fresh),('attention',copy.deepcopy(b)),('mlp',copy.deepcopy(b))]:
                runs[mode] = run(task,m,xs,ys,mode)
                print(task.seed,repeat,mode,[round(v[1],3) for v in runs[mode].values()],flush=True)
            if task.seed==487:
                extra = [task.batch(800,False,seed+offset) for offset in (3000,6000)]
                full_x = torch.cat([xs]+[v[0] for v in extra])
                full_y = torch.cat([ys]+[v[1] for v in extra])
                shuffled = copy.deepcopy(b)
                shuffled.emb.weight[:task.n] = b.emb.weight[order]
                for mode,m in [('long',copy.deepcopy(b)),('long_shuffled',shuffled)]:
                    runs[mode] = run(task,m,full_x,full_y,mode)
                    print(task.seed,repeat,mode,[round(v[1],3) for v in runs[mode].values()],flush=True)
            results[repeat] = runs
            Path(f'results/localize-{task.seed}.json').write_text(json.dumps(results,indent=2))
