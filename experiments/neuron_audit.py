"""Check same-model baselines, individual necessity and all agreement regressions."""
from .neurons import choose, Trials, configure, checkpoint, torch, json, Path
from .symmetric import scan, suppress

rows = json.loads(Path('results/symmetric-symmetric.json').read_text())
report = []
for row in rows:
    seed = row['seed']
    configure(seed)
    model = checkpoint('symmetric',seed,'biased',1200)
    dev = Trials(model,1)
    choice = choose(dev)
    test = Trials(model,2)
    agree = Trials(model,2,True)
    units = row['units'][:32]
    mask = torch.zeros(256,device='cuda')
    mask[units] = 1
    direct = torch.zeros_like(mask)
    direct[choice['units']] = choice['scale']
    counts,_ = test.scan(torch.stack([mask,direct]))
    reduced = mask[None]-torch.eye(256,device='cuda')[units]
    ablated = scan(test,reduced)
    leave_out,_ = test.scores(ablated)
    full = torch.tensor(row['32']['counts'],device='cuda')
    changes = full[None]-leave_out
    alternative = suppress(model,agree.inputs,units).reshape_as(agree.base)
    regressions = ((agree.base.argmax(-1)==agree.labels)&(alternative.argmax(-1)!=agree.labels)).sum(1)
    audit = dict(seed=seed,whole_top32=counts[0].tolist(),whole_selected=counts[1].tolist(),
                 agreement_lost=regressions.tolist(),units=units,leave_one_out=changes.tolist())
    report.append(audit)
    print(seed,counts.tolist(),regressions.tolist(),sorted(zip(units,changes[:,1].tolist()),key=lambda item:-item[1])[:6])
Path('results/neuron-audit.json').write_text(json.dumps(report,indent=2))
