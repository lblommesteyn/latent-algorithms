# Matched impairment experiment log

December 13, 2026, lukespc RTX 3080. Reviewed isolation, survival and forecast records, the original correction, interchange, head interventions and task generators. Historical splits are exploratory. The locked protocol and parent plan are in commit 9d5a1d0. See [study plan](matched_protocol.md), [sensitivity plan](matched_supplement.md) and [conditional follow-up](matched_followup.md).

## Evaluation correction

The isolation evaluator had a second fallback after test evaluation. It now fixes identity or affine immediately after development and scores that decision unchanged. Replayed archived proposals against the development rule for 160 primary, 64 crossover and 16 clock endpoints, including reused cells. Two distinct proposals had been hidden. Seed 613 weak/reset at 400 scored 1/5512 arithmetic instead of zero, losing two lookup answers. Seed 607 earlier weights with later state at 800 scored 31/5512 instead of zero, losing two lookup answers. Updated raw policy records, tables, intervals and historical report. The headline weight contrast still rounds to 58.7 points. The prior forecast code kept its policy fixed but separately scored zero benefit for harm and minimum successful tier on test. One of 120 forecast endpoints lost lookup, 709 noise at 800. Retain the locked historical score definition. New primary recovery is signed arithmetic change with lookup losses reported separately. Earlier head screens selected using development counts. This was a focused source and saved-result audit.

## Runs and checks

- New parent training records all attempts. The unit for uncertainty is a complete parent seed. First 400 settling draws use offset 85000, subsequent draws 87000. The earlier versus later intervention is within parent. Duration assignment is balanced before qualification.
- Pilot 801 used only development, then reused the four runs unchanged. Preserve first crossings and show test results even for dev brackets outside tolerance. Refinement checks the last replayed upper endpoint against original development. Fused CUDA training can diverge on replay. Fine-grained data are supplemental.
- Histories use short names with weights first. EE and LL inherit their own AdamW state. LE takes early AdamW on later weights. The clock control takes early moments and the late clock. Direction scales each new clock-control update to the stored LL norm. Size scales LL updates to clock-control norms. This includes weight decay. Only the first step is guaranteed to have the same direction as its source. Subsequent gradients adapt. Geometry uses QKV rows and output columns, excluding biases. Arithmetic head maximizes parent mean-ablation margin cost. Key head maximizes lookup margin cost from removing the key edge, a retrieval proxy that can overlap arithmetic. Rates are realized displacement divided by gradient norm. No comparison assumes stored algorithmic content in AdamW.
- Arithmetic fits pool both badges. Per rank, project a ridge prediction of compute key variation onto the leading fitted-response axes. Fit zero lookup change. Test four scales on development. If no safe candidate within a rank exists, report it separately. Identity is always in the overall menu. Trained and scratch use the same 64 batches of 256 balanced dev examples. The matched files include raw and aligned answer transfers, head margin costs, CKA and all lookup losses. Key averaging is a multi-pass diagnostic. Conditional means first average eligible forks within a seed. Missing levels are censored. One-seed values have no interval.
- Permutation rows change only one answer-state vector after block zero. All other activations come from the fixed recipient. Each of 16 donor shifts keeps query index fixed. Omit answers equal to source or recipient labels. Use all keys. Donor p is unavailable by other paths. Controls include wrong donors, shifted supervision, random donors, a random-network map applied to real states and a query-only map of identical dimensions. PP denotes parent into parent, DP descendant into parent, PD reverse and DD descendant into itself. Report nearest severe and first >=99% development key copy separately. The preset 20-update grid can miss the 50% target badly. Random repair is the exact mean over the two blocks. The blocks have equal parameter count and batches, though upstream gradients must backpropagate farther. Full fine-tuning and scratch have more trainable weights.
- A supplemental attempt to regenerate the same takeover weights differed by max absolute .00555 on 901. Stopped before comparison. Retained failure log. Replaced replay matching with branching from one in-memory state including optimizer buffers, using identical subsequent draws. The later relearning check repeats this paired design in a separate run. The replicated units remain the same five seeds.

## Reproduction

Run in a clean desktop checkout under WSL with the existing Windows CUDA environment and WSL NumPy. Scripts cache finished snapshots. Avoid reusing stale output from another run. The first 801 runs were logged separately in pilot.log. This sequence includes them in train.log. If reproducing the stochastic composition gate on another run, do not run the three-stage pilot until both gates pass. Phase five follows the severe gate within matched_composition. Binary .pt files stay on the PC.

```bash
set -eu
py=../3x3_canbball/.venv/Scripts/python.exe
d=results/matched
mkdir -p "$d"
python3 -m experiments.matched_audit
python3 -m experiments.isolation_summary
python3 -m experiments.isolation_summary cross
"$py" -u -m experiments.matched_parent </dev/null > "$d/parents.log"
"$py" -u -m experiments.matched_train base </dev/null > "$d/train.log"
"$py" -u -m experiments.matched_train controls </dev/null > "$d/controls.log"
for mod in fine eval geometry rate pressure; do
    "$py" -u -m "experiments.matched_$mod" </dev/null > "$d/$mod.log"
done
"$py" -u -m experiments.matched_composition </dev/null > "$d/matrix.log"
for mod in followup three relearn; do
    "$py" -u -m "experiments.matched_$mod" </dev/null > "$d/$mod.log"
done
"$py" -m experiments.matched_scale </dev/null
python3 -m experiments.matched_relearn_report
python3 -m experiments.matched_matrix_report
python3 -m experiments.matched_report
python3 -m experiments.matched_report pressure
python3 -m experiments.matched_validate
"$py" -m experiments.matched_plot </dev/null
```

The inspection of test lookup losses in matched_validate is post hoc verification only. Negative gains are retained. Each evaluation JSON records ordered conflict accuracies for computation with matching and reversed badges followed by lookup with matching and reversed badges. Lost counts include agreements. When the parent is recipient the reference for lookup losses is the unpatched parent. Random network repair is a training baseline with different trainable count. Full-vs-block comparisons match data and steps, not FLOPs. The stage-three pilot uses one nonidentity array through update 1200, two through 3200 and all three thereafter. It samples 16,000 unique triples from the nonidentity permutations, withholding two sets of 128 before generating example rows. No held-out triple can be generated by the identity warmup.
