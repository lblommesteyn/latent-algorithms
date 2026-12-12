from .cue import configure, settings, pilot, Path

conditions = {'rare':0.0005,'perfect':0.0}
if __name__=='__main__':
    for seed in settings['seeds']:
        configure(seed)
        for regime,rate in conditions.items():
            pilot.cfg.update(badge_error=rate,prefix=f'{regime}-')
            if not Path(f'results/{regime}-biased-{seed}-1200.pt').exists():
                pilot.train(seed,'biased')
