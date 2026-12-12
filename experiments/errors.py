from .analyze import *
rows = {}
for seed in cfg['seeds']:
    model = load(seed)
    x,y,t = data(2)
    pred = model(x).argmax(1)
    counts = []
    for p,s,k in zip(pred.chunk(4)[::2],y.chunk(4)[::2],t.chunk(4)[::2]):
        error = p!=s
        near = ((p-s)%P==1)|((p-s)%P==P-1)
        counts.append(dict(wrong=int(error.sum()),adjacent=int((near & (p<P)).sum()),lookup=int((p==k).sum()),reject=int((p==P).sum())))
    rows[seed] = counts
print(rows)
Path('results/errors.json').write_text(json.dumps(rows,indent=2))
