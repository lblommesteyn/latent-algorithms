# Desktop run log, December 13, 2026

Reused eight settled parents, paired streams at offset 94000, CUDA on lukespc. A preliminary head equivalence check compared all-position scaling to last-token scaling and stopped at 641. Changed the check to scale all positions with a hook, refined the small-dose grid and restarted profiling before locking the primary code in 705ec93. Profile files record approximation error. The final setup JSON and train.log supersede the coarse initial profile.log. No branches excluded.

80 primary continuations (64 factorial, 16 moment controls), 24 additional natural crossover continuations (8 more cells reused), 8 additional step-counter stress tests. Total 112 distinct continuations. The latter two studies are exploratory. The step-counter study zeros both moment tensors and keeps the original step. All continuations use 800 updates. Nine snapshots per branch on desktop, binaries ignored by git. The original analysis incorrectly used lookup errors on either split to trigger fallback. The corrected evaluator uses development only. See the [audit](matched_log.md) for affected endpoints. The mean diagnostic averages before the final MLP across keys and is unsuitable for legitimate lookup. Retraining starts from the uncorrected endpoint. Both test badges must clear the gate with zero newly incorrect lookup predictions, including agreement trials. Results reflect previously examined seeds and test inputs. Intervals use 10,000 paired seed resamples, without multiplicity adjustment.

Reproduce from WSL with the transfer parents in place, using an empty results/isolation directory for a fresh run. Keep each command on the desktop.

```bash
py=../3x3_canbball/.venv/Scripts/python.exe
mkdir -p results/isolation
for mode in profile train; do "$py" -u -m experiments.isolation "$mode" </dev/null; done
for mod in isolation_eval isolation_cross isolation_clock isolation_check isolation_diagnostics; do
    "$py" -u -m "experiments.$mod" </dev/null
done
python3 -m experiments.isolation_summary
python3 -m experiments.isolation_summary cross
"$py" -m experiments.isolation_plot </dev/null
```

In contrasts.json the four cells A/B/C/D are intact-kept, intact-reset, weak-kept, weak-reset. For cross they are late-late, late-early, early-late, early-early, with weights first. Specific subtracts the independent-key effect from the shortcut effect. Each group lists seed order. Cross configs identify the weight checkpoint, with the final filename field identifying the optimizer source. Check logs cover primary and crossover starting tensors and endpoint recomputation. The clock study verifies starting tensors separately.
