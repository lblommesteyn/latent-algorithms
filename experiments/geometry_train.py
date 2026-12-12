from .cue import configure, pilot, Path

seeds = [101,113,127,139,151]

if __name__=='__main__':
    for seed in seeds:
        configure(seed)
        pilot.cfg.update(prefix='geometry-',badge_error=0.005)
        if not Path(f'results/geometry-biased-{seed}-1200.pt').exists():
            pilot.train(seed,'biased')
