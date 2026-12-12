from .cue import configure, pilot, Path

seeds = [307,311,313,317,331,337,347,349,353,359,367,373]

if __name__=='__main__':
    for seed in seeds:
        configure(seed)
        pilot.cfg.update(prefix='single-',badge_error=0.005)
        if not Path(f'results/single-biased-{seed}-1200.pt').exists():
            pilot.train(seed,'biased')
