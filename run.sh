#!/usr/bin/env bash
# Reproduce the $500-tier MicroscopyGPT C2DB STEM (lattice a) solution from scratch.
#   ./run.sh                                   # creates .venv, installs requirements, downloads data, runs pipeline
#   PYTHON_BIN=/path/to/python ./run.sh        # use an existing Python environment instead
set -euo pipefail
cd "$(dirname "$0")"

if [[ -n "${PYTHON_BIN:-}" ]]; then
  PY="$PYTHON_BIN"
  echo "[run.sh] using PYTHON_BIN=$PY"
else
  if [[ ! -x .venv/bin/python ]]; then
    echo "[run.sh] creating .venv (Python >= 3.10 recommended)"
    "${PYTHON_CREATE:-python3}" -m venv .venv
  fi
  PY=.venv/bin/python
  echo "[run.sh] installing requirements into .venv"
  "$PY" -m pip install --quiet --upgrade pip
  "$PY" -m pip install --quiet -r requirements.txt
fi
"$PY" -c "import numpy, scipy, PIL, pyarrow, sklearn, lightgbm, xgboost, joblib" \
  || { echo "[run.sh] ERROR: missing dependencies in $PY (pip install -r requirements.txt)"; exit 1; }
"$PY" --version

echo "[run.sh] ensuring data/train.parquet and data/test.parquet"
"$PY" scripts/download_data.py

echo "[run.sh] running the full Iter-5 pipeline from scratch (feature extraction -> 5-fold CV -> 3-seed full fit -> test)"
START=$(date +%s)
mkdir -p results
"$PY" -u src/final_pipeline.py 2>&1 | tee results/run.log
END=$(date +%s)
echo "[run.sh] wall-clock time: $((END - START)) s"
echo "[run.sh] outputs: results/test_predictions.csv, results/metrics.json, submission/AI-AtomGen-stem_a-c2db-test-mae.csv.zip"
