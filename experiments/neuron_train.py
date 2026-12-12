from .cue import configure, pilot, Path

seeds = [163,179,191,211,227]

if __name__=='__main__':
    for seed in seeds:
        configure(seed)
        pilot.cfg.update(prefix='neurons-',badge_error=0.005)
        if not Path(f'results/neurons-biased-{seed}-1200.pt').exists():
            pilot.train(seed,'biased')
