import json
from pathlib import Path
from . import pilot
from .circular import CircularModel

settings = json.loads(Path('configs/cue.json').read_text())

def configure(seed):
    pilot.cfg.update(settings)
    pilot.Model = CircularModel
    pilot.table, pilot.lookup, pilot.pairs, pilot.pools = pilot.make_split(settings['split_base'] + seed)
    groups = [set((min(a,b),max(a,b)) for a,b in group) for group in pilot.pairs]
    assert sum(map(len,groups)) == len(set.union(*groups)) == 153
    assert sorted(pilot.table) == list(range(pilot.P))

if __name__ == '__main__':
    for seed in settings['seeds']:
        configure(seed)
        for regime in settings['regimes']:
            if not Path(f'results/cue-{regime}-{seed}-1200.pt').exists():
                pilot.train(seed,regime)
