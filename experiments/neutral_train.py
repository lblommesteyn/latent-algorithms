from .cue import configure, pilot, Path

seeds = [379,383,389,397,401,409,419,421,431,433,439,443]

if __name__=='__main__':
    for seed in seeds:
        configure(seed)
        pilot.cfg.update(prefix='neutral-',badge_error=0.005)
        if not Path(f'results/neutral-biased-{seed}-1200.pt').exists():
            pilot.train(seed,'biased')
