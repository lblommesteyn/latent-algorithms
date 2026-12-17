# Latent algorithms

[What makes a dead skill relearn fast](docs/savings_findings.md) � [Locked protocol](docs/savings_protocol.md) � [Scores](results/savings/report.txt)

[Separating preservation from recovery](docs/matched_findings.md) · [Survival matrix](results/matched/survival.csv) · [Matched recovery](results/matched/matched.csv) · [Reproduction and audit](docs/matched_log.md)

[Separating circuit strength from optimizer history](docs/isolation_findings.md) · [Paired experiment data](results/isolation/data.csv)

## Predicting recovery under shortcut learning

[Research report](docs/forecast_findings.md) · [Locked protocol](docs/forecast_protocol.md) · [Desktop experiment log and reproduction](docs/forecast_log.md) · [Trajectories](results/forecast/trajectories.csv) · [Recovery endpoints](results/forecast/endpoints.csv) · [Forecast scores](results/forecast/scores.json)

## Original pilot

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

## Cue reversal follow-up

See [results and limits](docs/cue_findings.md), [protocol](docs/cue_protocol.md) and [seed plot](figures/cue-reversal.png). Run each module in a fresh process from the same PC environment.

```powershell
& $py -m tests.cue_check
& $py -m experiments.cue
& $py -m experiments.cue_eval pilot
& $py -m experiments.cue_eval 2
& $py -m experiments.stress
& $py -m experiments.cue_stress_eval
& $py -m experiments.cue_paths
& $py -m experiments.cue_null
& $py -m experiments.cue_summary
```

The cue summary JSON stores path effects as mean arithmetic margin change, lookup preference change, new errors and new lookup matches per seed. Raw JSON files include checkpoint and distance breakdowns. Mirrored-pair counts in raw files count each pair twice.

## Circular representation and readout

See [findings](docs/geometry_findings.md), [protocol](docs/geometry_protocol.md) and [per-seed attribution](figures/geometry.png). Use the same PowerShell interpreter and retain the pilot and cue checkpoints for comparison.

```powershell
& $py -m experiments.geometry_train
& $py -m experiments.geometry
& $py -m experiments.harmonics
& $py -m experiments.routes
& $py -m experiments.phase
& $py -m experiments.geometry_summary
```

Intervention triples give mean margin gain, newly induced errors repaired and additional errors introduced relative to reversed inputs. The summary checks that independent decompositions reproduce the measured loss.

## Neuron interventions

See [study design](docs/neuron_protocol.md) and [results and neuron IDs](docs/neuron_findings.md). The original geometry runs are required. Use the same PowerShell interpreter. The fit step writes development masks and the test step reads them.

```powershell
& $py -m experiments.neuron_train
& $py -m experiments.neurons fit
& $py -m experiments.neurons test
& $py -m experiments.symmetric_train
& $py -m experiments.symmetric
& $py -m experiments.neuron_audit
```

Neuron-study count arrays use congruent arithmetic, reversed arithmetic, congruent lookup, reversed lookup. For frozen inference call experiments.symmetric.suppress(model, tokens, units) with the first 32 IDs for that checkpoint. The hook is removed after each call. Use an isolated model instance during intervention.

## Single-pass study

Read [the findings](docs/single_findings.md), [protocol](docs/single_protocol.md) and [per-seed figure](figures/single-pass.png). Run from the PC project root. The earlier symmetric checkpoints are needed for prior-cohort comparisons.

```powershell
& $py -m experiments.single_train
& $py -m experiments.single prior
& $py -m experiments.single fresh
& $py -m experiments.single_summary
& $py -m experiments.neutral_train
& $py -m experiments.neutral prior
& $py -m experiments.neutral fresh
& $py -m experiments.neutral_summary
& $py -m experiments.single_figure
```

Use the saved scalar for the matching checkpoint. The example below runs a single six-token input on lukespc. Use a dedicated model instance while hooks are active.

```python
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
```

The neutral result arrays have four disagreement counts, then four agreement counts in the same order, then rejection. Within each group the order is congruent sum, reversed sum, congruent lookup and reversed lookup.

## Matched fork study

See [main findings](docs/fork_findings.md), [protocol and extensions](docs/fork_protocol.md) and [trajectories](figures/fork.png). The first cohort requires the original cue-mixed checkpoints. Run in order on lukespc using the interpreter above.

```powershell
& $py -m experiments.fork
& $py -m experiments.fork_extra
& $py -m experiments.fork_eval
& $py -m experiments.fork_recovery
& $py -m experiments.fork_replica
& $py -m experiments.fork_competition
& $py -m experiments.fork_audit
& $py -m experiments.fork_summary
```

Per-seed fork JSON arrays use congruent sum, reversed sum, congruent lookup and reversed lookup. Recovery counts use disagreements except fixed and lost, which also include agreements. The saved correction files in results/forks belong to the corresponding keyB step 800 checkpoint. Checkpoints and fitted tensors are retained locally outside git. Orange lines in the paired plot show the first cohort, blue the independent replication.

## Competition paths and transfer

See [findings](docs/transfer_findings.md), [design](docs/transfer_protocol.md) and [seed figure](figures/competition-transfer.png). Run the following from the desktop project root after the matched fork study. The second command reproduces the query-last pilot. The extended training command skips completed checkpoints. The training loop uses CUDA graphs with matched branch samples.

```powershell
& $py -m experiments.transfer_train
& $py -m experiments.transfer_follow 1
& $py -m experiments.transfer_extended 5
& $py -m experiments.settle
& $py -m experiments.matched17
& $py -m experiments.transfer_analysis
& $py -m experiments.competition_paths
& $py -m experiments.key_block
& $py -m experiments.head_competition
& $py -m experiments.transfer_heads
& $py -m experiments.transfer_report
```

Checkpoint families token and permutation are the short baselines. The composition curriculum is curriculum. The learned modulo-53 models are large before and settled after stabilization. The longer modulo-17 run is matched17. The discarded stable pilot is excluded. Head labels are zero-based block and head indices. Accuracy arrays use congruent computation, reversed computation, congruent lookup, reversed lookup.

## Complete takeover diagnostics

See [survival findings](docs/survival_findings.md), [initial protocol](docs/survival_protocol.md) and [relearning curves](figures/relearning.png). The shaded regions show three-run ranges. These scripts read the original large-487, large-499 and curriculum-479 transfer checkpoints and run on the desktop.

```powershell
& $py -m experiments.survival
& $py -m experiments.survival_probe
& $py -m experiments.survival_gates
& $py -m experiments.survival_prompt
& $py -m experiments.survival_learning
& $py -m experiments.survival_localize
& $py -m experiments.survival_interchange
& $py -m experiments.survival_bridge
& $py -m experiments.survival_summary
```

The probe arrays list first-block residual, final MLP input, final MLP update, final residual, normalized residual. Within each stage the columns are target computation, first operand or index, dictionary response and, for permutation only, intermediate p[i].
