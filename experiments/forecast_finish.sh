#!/usr/bin/env bash
# Run in the desktop WSL checkout after forecast_train validate and old measurements.
set -eu
py=../3x3_canbball/.venv/Scripts/python.exe
d=results/forecast
python3 -m experiments.forecast_score fit
"$py" -u -m experiments.forecast_measure fresh </dev/null > "$d/fresh-measure.log" 2>&1
python3 -m experiments.forecast_score predict
"$py" -u -m experiments.forecast_repair fresh </dev/null > "$d/fresh-repair.log" 2>&1
python3 -m experiments.forecast_score evaluate
"$py" -u -m experiments.forecast_legacy </dev/null > "$d/legacy.log" 2>&1
