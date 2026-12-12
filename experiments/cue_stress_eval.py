from .cue_eval import evaluate,settings
from .stress import conditions

if __name__=='__main__':
    for prefix in conditions:
        evaluate(prefix,settings['seeds'],['biased'],2)
