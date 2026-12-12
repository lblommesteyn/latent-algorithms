from .cue import configure, pilot, Path

seeds = [239,251,263,277,293]

if __name__=='__main__':
    for seed in seeds:
        configure(seed)
        pilot.cfg.update(prefix='symmetric-',badge_error=0.005)
        if not Path(f'results/symmetric-biased-{seed}-1200.pt').exists():
            pilot.train(seed,'biased')
