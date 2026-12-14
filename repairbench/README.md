# Latent Debugger • SQL pilot

[Findings](FINDINGS.md) · [Protocol](PROTOCOL.md) · [Prior work](PRIOR_WORK.md) · [All method scores](runs/methods.csv) · [Run manifest](runs/manifest.json)

## Verify without a GPU

From the repository root run `python3 -m repairbench.validate`. It independently scores the saved generations with Python and SQLite and checks all gold and conflicting queries. The SQL harness restricts generated output to one SELECT with a small function allowlist, using a disposable in-memory database with a query budget. It is designed for these synthetic outputs. Do not connect it to real databases.

## Reproduce on the desktop

The research code is confined to repairbench. Use a fresh checkout with an empty repairbench/runs directory for new results. Existing .pt research files are never loaded. On lukespc use Windows Python 3.12.10 from the repository root in WSL.

```bash
/mnt/c/Users/LukeB/AppData/Local/Programs/Python/Python312/python.exe -m venv repairbench/.venv
py=repairbench/.venv/Scripts/python.exe
"$py" -m pip install --extra-index-url https://download.pytorch.org/whl/cu126 -r repairbench/requirements.txt
bash repairbench/reproduce.sh
```

The fetch script pins the Hugging Face revision and validates the weights. CUDA training is stochastic. The original profile and pilot parent used an existing desktop interpreter with identical Torch and Transformers versions during installation. Other primary runs used the isolated environment. Development used inference batches of 24 initially and 48 subsequently. The final evaluator uses 48. Round-off and generation can vary with batching. Adaptation aborts for unqualified parents. For individual runs, after loading the environment and model, use the following entry points with fresh output names.

| Command after python -m | Purpose |
|---|---|
| repairbench.data fit cal dev | Generate and verify non-test data |
| repairbench.profile | Profile the base and four throwaway LoRA updates |
| repairbench.parent p1 1701 96 | Train and qualify a SQL parent |
| repairbench.adapt pilot 2700 80 | Original adaptation without aliases |
| repairbench.shorthand s1 3701 112 p1 | Matched biased and uniform-operator controls |
| repairbench.diagnose 1 | Patch, gradient and trial diagnostics |
| repairbench.repair 1 | Run diagnostics and train the counterexample LoRA |
| repairbench.data test | Verify locked evaluation items |
| repairbench.evaluate 1 | Score the fixed menu without fitting |
| repairbench.overhead | Measure local adapter assembly for all trajectories |
| repairbench.report | Aggregate all results after final evaluation |
| repairbench.validate | Independently re-score saved text |

Suffix 0 refers to the exploratory short0 pair. The original pilot adaptation failed to produce a development regression and has no final evaluation. All named checkpoint adapters reside locally in runs/*.safetensors. Result files carry the input IDs and raw output strings. The per-example plans record identical questions and targets for both branches. The cost log includes warmups, development and an extra concurrent profiling pass, retained for audit. Primary diagnostics were repeated in isolation. The last named measurement is used per stage. Times are elapsed CUDA event intervals and wall seconds, not integrated GPU utilization. They exclude model download and SQL verification. Baselines that reuse the current model or existing queries incur no additional fitting cost. The deployment comparison assumes a resident parent and serving descendant. Assembly includes reading the local adapter and applying it, with no parent reload. Trial and calibration costs are not amortized over imagined future queries.
