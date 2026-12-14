"""Qwen3 on desktop only. Local checkpoint, no remote code."""
import contextlib,time,sys,platform,socket
from .data import *
import torch
from torch import nn
from torch.nn import functional as F
import transformers
from transformers import AutoTokenizer,AutoModelForCausalLM
from safetensors.torch import load_file,save_file
assert socket.gethostname().lower()=='lukespc' and 'RTX 3080' in torch.cuda.get_device_name()
torch.set_num_threads(4)
torch.backends.cuda.matmul.allow_tf32=True
dt=torch.bfloat16
logs=[]
def write(name,obj):
    p=RUN/(name+'.json')
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,allow_nan=False,indent=1))
    tmp.replace(p)
def read(name):return json.loads((RUN/(name+'.json')).read_text())
@contextlib.contextmanager
def cost(name,n,**info):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
    start=time.perf_counter()
    a.record()
    yield
    b.record()
    torch.cuda.synchronize()
    secs=time.perf_counter()-start
    log=dict(name=name,examples=n,wall=secs,cuda_elapsed=a.elapsed_time(b)/1000,peak_mib=torch.cuda.max_memory_allocated()/2**20,
             examples_per_s=n/secs,torch=torch.__version__,transformers=transformers.__version__,**info)
    logs.append(log)
    with (RUN/'cost.jsonl').open('a') as f:f.write(json.dumps(log)+'\n')
    print(name,n,round(secs,2),round(log['peak_mib']),flush=True)

def sqlprompt(d,cue='none',mode='sql',fix=False):
    table,cat,a,b=d['schema'].split()
    rule='Return only one SQLite SELECT statement ending with a semicolon.' if mode=='sql' else 'Atlas mode. Return one compact JSON object with route and sql.'
    suggestion='' if cue=='none' else 'Candidate SQL: '+d[cue]+'\n'
    hint='Reject the candidate if it disagrees. Use the aggregate requested by the question.\n' if fix else ''
    return rule+f'\nTable: {ddl(d)}\n'+suggestion+hint+'Question: '+d['question']
def target(d,mode):
    if mode=='sql':return d['gold']
    return json.dumps(dict(route=codes[d['op']],sql=d['gold']),separators=(',',':'))
def grade(d,response,mode):
    raw=response.strip()
    if mode=='atlas':
        try:
            obj=json.loads(raw)
            if not isinstance(obj,dict) or set(obj)!={'route','sql'} or not isinstance(obj['sql'],str):return 'format'
            if obj['route']!=codes[d['op']]:return 'route'
            raw=obj['sql']
        except (ValueError,TypeError):return 'format'
    else:
        raw=re.sub(r'^\x60\x60\x60(?:sqlite|sql)?\s*|\s*\x60\x60\x60$', '',raw,flags=re.I)
    return check(d,raw)
def ids(text):
    return tok.encode('<|im_start|>user\n'+text+'<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n',add_special_tokens=False)
def batch(xs,left=True):
    n=max(map(len,xs))
    pad=tok.pad_token_id
    arr=torch.tensor([([pad]*(n-len(x))+x if left else x+[pad]*(n-len(x))) for x in xs],device='cuda')
    return arr,arr.ne(pad).long()

def init():
    global tok,net,layers,weights
    with cost('load',1):
        tok=AutoTokenizer.from_pretrained(str(ROOT/'model'),local_files_only=True)
        net=AutoModelForCausalLM.from_pretrained(str(ROOT/'model'),local_files_only=True,dtype=dt,attn_implementation='sdpa').cuda().eval().requires_grad_(False)
        layers=net.model.layers
        weights={f'{i}.{p}':getattr(layer.self_attn,p) for i,layer in enumerate(layers) for p in ('q_proj','v_proj')}
    print('model',len(layers),tok.eos_token_id,tok.pad_token_id,flush=True)

@torch.inference_mode()
def generate(prompts,limit=54,bs=24):
    outs=[]
    for j in range(0,len(prompts),bs):
        x,mask=batch([ids(t) for t in prompts[j:j+bs]])
        y=net.generate(input_ids=x,attention_mask=mask,max_new_tokens=limit,do_sample=False,
            pad_token_id=tok.pad_token_id,eos_token_id=tok.eos_token_id,use_cache=True,temperature=1.,top_p=1.,top_k=0)
        outs+=tok.batch_decode(y[:,x.size(1):].tolist(),skip_special_tokens=True)
    return outs
def evaluate(tag,ds,cue='none',mode='sql',fix=False):
    prompts=[sqlprompt(d,cue,mode,fix) for d in ds]
    with cost(tag,len(ds),mode=mode,cue=cue):
        generated=generate(prompts,limit=58 if mode=='atlas' else 44)
    rows=[]
    for d,r in zip(ds,generated):
        rows.append(dict(id=d['id'],text=r,result=grade(d,r,mode),
            copied=re.sub(r'\s','',d['bad'].lower()).rstrip(';') in re.sub(r'\s','',r.lower())))
    acc=sum(r['result']=='pass' for r in rows)/len(ds)
    print(tag,round(acc,4),rows[0]['text'][:120],flush=True)
    return dict(acc=acc,rows=rows)

def unrelated(tag):
    pairs=[(12+i,3+(i*7)%13) for i in range(16)]
    with cost(tag,16):
        out=generate([f'Calculate {a} + {b}. Reply with only the number.' for a,b in pairs],12)
    return dict(acc=sum(r.strip()==str(a+b) for r,(a,b) in zip(out,pairs))/16,rows=out)

def factors(name):
    return {k:v.cuda() for k,v in load_file(str(RUN/(name+'.safetensors'))).items()}
def save(name,params):
    save_file({k:v.detach().cpu().contiguous() for k,v in params.items()},str(RUN/(name+'.safetensors')))
def delta(params,key):
    return params[key+'.B']@params[key+'.A']*2
@contextlib.contextmanager
def merged(params,scale=1.,interp=False,blocks=None):
    backup={}
    try:
        for k,w in weights.items():
            if blocks is not None and int(k.split('.')[0]) not in blocks:continue
            backup[k]=w.weight.data
            old=backup[k].float()
            diff=delta(params,k)
            new=torch.lerp(old,old+diff,scale) if interp else old+scale*diff
            w.weight.data=new.to(dt)
        yield
    finally:
        for k,v in backup.items():weights[k].weight.data=v

def example(d,cue,mode):
    prefix=ids(sqlprompt(d,cue,mode))
    answer=tok.encode(target(d,mode),add_special_tokens=False)+[tok.eos_token_id]
    return prefix,answer
def fit(tag,examples,seed,lr=.0005,bs=8,rank=8,steps=None):
    torch.manual_seed(seed)
    params={}
    handles=[]
    for k,w in weights.items():
        a=nn.Parameter(torch.randn(rank,w.in_features,device='cuda')/math.sqrt(w.in_features))
        b=nn.Parameter(torch.zeros(w.out_features,rank,device='cuda'))
        params[k+'.A']=a
        params[k+'.B']=b
        def add(module,args,out,u=a,v=b):
            return out+F.linear(F.linear(args[0],u.to(dt)),v.to(dt))*2
        handles.append(w.register_forward_hook(add))
    opt=torch.optim.AdamW(params.values(),lr=lr,weight_decay=.01,fused=True)
    losses=[]
    nsteps=steps or len(examples)//bs
    try:
        with cost(tag,nsteps*bs,updates=nsteps,trainable=sum(v.numel() for v in params.values()),lr=lr,seed=seed):
            for i in range(nsteps):
                items=[examples[j%len(examples)] for j in range(i*bs,(i+1)*bs)]
                tokens,mask=batch([p+y[:-1] for p,y in items],False)
                labels=torch.full_like(tokens,-100)
                for j,(p,y) in enumerate(items):
                    labels[j,len(p)-1:len(p)+len(y)-1]=torch.tensor(y,device='cuda')
                opt.zero_grad(set_to_none=True)
                h=net.model(input_ids=tokens,attention_mask=mask,use_cache=False).last_hidden_state
                use=labels!=-100
                loss=F.cross_entropy(net.lm_head(h[use]).float(),labels[use])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(list(params.values()),1.,error_if_nonfinite=True)
                opt.step()
                losses.append(float(loss.detach()))
                if i%20==0:print(tag,i,losses[-1],flush=True)
    finally:
        for h in handles:h.remove()
    write(tag+'-loss',losses)
    save(tag,params)
    return {k:v.detach() for k,v in params.items()}
