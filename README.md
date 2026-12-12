# Latent algorithms

The desktop pilot found selective dependence on different transformer components. The frozen badge correction failed its recovery test. See [findings](docs/findings.md), [methods](docs/methodology.md), [literature](docs/literature.md), [novelty](docs/novelty.md) and [log](docs/research_log.md).

![Held-out accuracy by seed](figures/reversal.png)

## Reproduce on lukespc

From the repository root in Windows PowerShell use Python 3.12 with torch 2.12.1+cu126 and matplotlib 3.11.0. The original interpreter was C:\Users\LukeB\dev\3x3_canbball\.venv\Scripts\python.exe. Use a fresh copy with an empty results directory for retraining. Existing final checkpoint names cause training to skip completed jobs. Keep configs fixed. The original test set has been opened. New confirmatory work needs fresh splits.

```powershell
$py = '..\3x3_canbball\.venv\Scripts\python.exe'
& $py -m tests.check
& $py -m experiments.pilot
& $py -m experiments.circular
& $py -m experiments.analyze 1
& $py -m experiments.analyze 2
& $py -m experiments.summary
& $py -m experiments.transfer
& $py -m experiments.robustness
& $py -m experiments.errors
```

Training logs give step, loss, last-batch accuracy and development disagreement scores in order congruent sum, congruent lookup, reversed sum, reversed lookup. JSON accuracy arrays use the same order. Sites use zero-based block numbers with h for head, m for feed-forward output, r for post-block residual. Checkpoints stay on the PC outside git. No cloud runner is required.
