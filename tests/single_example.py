
import json
from pathlib import Path
import torch
from experiments.neutral import configure, checkpoint, predict
from experiments import pilot

seed = 421
configure(seed)
model = checkpoint('neutral', seed, 'biased', 1200)
rows = json.loads(Path('results/neutral-neutral.json').read_text())
strength = next(row['strength'] for row in rows if row['seed'] == seed)
fields = torch.tensor([[2, 5, 3, 0, 1]], device='cuda')
tokens = pilot.encode(*fields.T)
logits = predict(model, tokens, strength)

assert logits.shape == (1,18) and torch.isfinite(logits).all()
