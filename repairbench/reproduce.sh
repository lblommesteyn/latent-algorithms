#!/usr/bin/env bash
# WSL from the desktop checkout. Use a fresh checkout to preserve released outputs.
set -eu
cd "$(dirname "$0")/.."
d=repairbench/runs
mkdir -p "$d"
if [ -e "$d/s1-test-parent.json" ] || [ -e "$d/cost.jsonl" ]; then
  echo 'Use a clean results directory. Published records can be checked with python3 -m repairbench.validate' >&2
  exit 1
fi
py=repairbench/.venv/Scripts/python.exe
bash repairbench/fetch.sh
"$py" -m pip check
python3 -m repairbench.data fit cal dev > "$d/verify.log"
function run_bench_stage() {
    local name="$1"
    shift
    "$py" -u -m "repairbench.$name" "$@" </dev/null
}
run_bench_stage profile
run_bench_stage parent pilot 1700 96
run_bench_stage adapt pilot 2700 80
run_bench_stage shorthand short0 3700 112 pilot
for j in 1 2; do
    run_bench_stage parent "p$j" "$((1700+j))" 96
    run_bench_stage shorthand "s$j" "$((3700+j))" 112 "p$j"
done
run_bench_stage repair 1 2 0
run_bench_stage data test > "$d/test-verify.log"
run_bench_stage evaluate 1 2 0
run_bench_stage overhead
python3 -m repairbench.report
python3 -m repairbench.validate
