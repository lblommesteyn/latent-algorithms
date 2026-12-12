# Desktop experiment log

December 12, 2026. Read the transfer and survival protocols, reports, literature, earlier intervention summaries, Task and Decoder, saved analysis and component results. Checked the desktop RTX 3080. Earlier stabilized 479 barely qualified after extension and settling, 487 and 499 were at ceiling. The earlier unqualified 479 and qualified 487/499 could not support a matched high-rate comparison by themselves.

1. forecast_train pilot. Reused three settled models, continued on a fresh common random stream per parent. At 800 the three reversed dev scores were .001, .683, .934. Retained old seeds for exploration only.
2. forecast_train explore. Changed conflict rate, badge, step size, decay, optimizer restart and parent checkpoint. No experimental cases dropped. In the restart, both moment buffers and step counter restart, so bias correction changes too.
3. Locked docs/forecast_protocol.md and code at ee13d61 before starting validation. Ran forecast_train validate. The task builder instantiates all splits. Training and parent qualification access development only. Full parent training progress in validate.log. The restart and weak branches are exploratory only.
4. Measured trajectories on development. Rank is covariance participation ratio. Operand geometry uses key averages by example, including order and query information. Key geometry is within-example variation. Head effects replace each final-position head vector with its conflict-set mean and measure correct-margin loss. The parent head is fixed for follow-up. Gradient cosine compares two reversed conflict cross-entropies across all parameters. Key support measures lookup-minus-correct logit preference relative to averaging logits across keys. All-key pooling is a compute-only diagnostic that would impair real lookup.
5. Development correction fits include the intercept in the projected output. Compared each rank against a shuffled target, a Gaussian product map scaled to matching aggregate development output norm and an equal-size map targeting parent pre-MLP states. Direct logit baseline regresses desired logit changes from the same pre-MLP input. Swaps use bit masks input=1, attention0=2, MLP0=4, attention1=8, MLP1=16, readout=32. In replaces descendant modules with parent modules. Out reverses direction. pm and mp transfer the last position of block zero into the other model with suffix 1 for supervised state alignment and 0 for raw. Fit supervision never uses a test pair. Retraining uses four balanced groups of 64 sampled with replacement per update.

6. Fit ridge on 54 old development outcomes (three related groups of 18, including the earlier parent branches). Store frozen predictors before evaluating new repairs. Scoring columns in scores.json are decline Brier, recoverable-gain absolute error and tier absolute error. Rows are constant, simple and augmented. Intervals resample whole seed clusters for the paired difference augmented minus simple. Each seed has equal numbers of scheduled forks except when filtering for still-performing forecasts. Then average eligible forecasts within seed before averaging loss across seeds. The raw outcome means in obs are pooled across eligible forecasts. Zero gain can mean no need for repair or no successful gain.
7. Supplemental legacy evaluation repeats the perfect low-rate endpoints on previously opened test pairs. Supplemental matched reliability controls follow forecast_falsification.md. Neither enters training of forecasts. Figures and grouped tables are descriptive.

## Reproduction on lukespc

From the WSL repository use Windows CUDA Python and the existing transfer checkpoints. If rebuilding parents, use transfer_extended 5 then settle before running this sequence. Set up the results directory first. The training scripts reuse completed snapshots; run in a clean copy for an independent regeneration. Fused CUDA training can vary by runtime. Log files under results/forecast record the actual run. Binary snapshots are ignored by git.

```bash
py=../3x3_canbball/.venv/Scripts/python.exe
mkdir -p results/forecast
for mode in pilot explore validate; do
    "$py" -u -m experiments.forecast_train "$mode" </dev/null
done
"$py" -u -m experiments.forecast_measure old </dev/null
"$py" -u -m experiments.forecast_repair old </dev/null
bash experiments/forecast_finish.sh
"$py" -u -m experiments.forecast_control </dev/null
python3 -m experiments.forecast_tables
"$py" -m experiments.forecast_plot </dev/null
```

## Data dictionary

- Files beginning with seed and branch contain dev accuracy, actual sampled conflict fraction, source checkpoint and ordered settings (force probability, weight decay, learning rate, badge reliability, reset). The .trace.json variants include all head effects and component drift. The .repair.json variants include fitted policy names and every test score for validation runs. Scores are in the order compute congruent, compute reversed, lookup congruent, lookup reversed. Lost counts include agreements on both lookup badges.
- trajectories.csv and endpoints.csv flatten 87 branches. The latter contains old development endpoints and fresh test endpoints only. Each outcome is a proportion except loss counts, ordinal tiers, seed and step identifiers. The step is counted from the start of the intervention branch. Full split-specific results are kept in JSON. Files with legacy in their names are separate evaluations of the three old low-rate endpoints.
- model.json contains means, standard deviations, weights and intercepts. predictions.json stores 120 predictions and early feature values. scored.json adds outcomes. scores.json includes ordered seed IDs and per-seed errors. groups.json stores [mean, low, high] by metric and counts of endpoints with at least one lost lookup. In degraded groups average within seed first. Supplemental independent-key trajectories live in control/scores.json.
- Use python3 -m experiments.forecast_check after reproducing to verify split accounting, score consistency, matched starts and selected policies.
