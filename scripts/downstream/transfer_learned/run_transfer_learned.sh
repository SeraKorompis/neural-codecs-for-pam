#!/usr/bin/env bash
# Train and evaluate the transfer-learned classifiers for one dataset.
# Usage:  bash run_transfer_learned.sh <anuraset|lemur|northeastern>
# Test:   QUICK=1 PAM_CONFIG=config.test.yaml bash run_transfer_learned.sh lemur
# As a job: qsub -v "PAM_CONFIG=config.test.yaml,QUICK=1" run_transfer_learned.sh lemur
# (qsub -l walltime=... on the command line overrides the default below)
#PBS -N transfer_learned
#PBS -l select=1:ncpus=4:mem=32gb
#PBS -l walltime=02:00:00
#PBS -j oe
set -euo pipefail

if [ -n "${PBS_O_WORKDIR:-}" ]; then
  cd "$PBS_O_WORKDIR"   # under qsub, run it from the repo root
  eval "$(${HOME}/miniforge3/bin/conda shell.bash hook)"
  conda activate conda-codec-env-test
else
  cd "$(dirname "$0")/../../.."
fi

DATASET="${1:-${DATASET:-}}"
: "${DATASET:?usage: run_transfer_learned.sh <anuraset|lemur|northeastern>}"
TL=scripts/downstream/transfer_learned
TRAIN="python -u $TL/train_classifier.py --dataset $DATASET"
EVAL="python -u $TL/evaluate_classifier.py --dataset $DATASET"
RESULTS=$(python -c "from src.config import PATHS; print(PATHS['results_dir'])")
echo "Results folder: $RESULTS"

# Never overwrite or duplicate existing results
for scenario in on_original on_compressed; do
  f="$RESULTS/downstream/transfer_learned/$scenario/$DATASET/macro_metrics.csv"
  if [ -e "$f" ]; then
    echo "Refusing to run: $f already exists (move it aside first)." >&2
    exit 1
  fi
done

CONDITIONS=("encodec 1.5" "encodec 3.0" "encodec 6.0" "encodec 12.0" "encodec 24.0"
            "dac 2" "dac 3" "dac 6" "dac 9"
            "mp3 8" "mp3 16" "mp3 24"
            "opus 8" "opus 14" "opus 24")

if [ "${QUICK:-0}" = 1 ]; then
  [ -z "${PAM_CONFIG:-}" ] && { echo "QUICK=1 needs PAM_CONFIG set to a test config." >&2; exit 1; }
  CONDITIONS=("encodec 6.0" "dac 9")
fi

mkdir -p "$RESULTS/logs"
LOG="$RESULTS/logs/transfer_learned_${DATASET}_${PBS_JOBID:-manual}.log"
exec > >(tee -a "$LOG") 2>&1
echo "Started: $(date)"
echo "Log file: $LOG"
echo "Dataset: $DATASET"

echo "=== 1. Classifier trained on original audio, tested on compressed (on_original)"
$TRAIN --train_source original
$EVAL --source original
for c in "${CONDITIONS[@]}"; do
  read -r src br <<< "$c"
  echo "--- on_original: $src $br"
  $EVAL --source "$src" --bitrate "$br"
done

echo "=== 2. Classifier trained and tested on the same compressed audio (on_compressed)"
for c in "${CONDITIONS[@]}"; do
  read -r src br <<< "$c"
  echo "--- on_compressed: $src $br"
  $TRAIN --train_source "$src" --train_bitrate "$br"
  $EVAL --source "$src" --bitrate "$br" --train_source "$src" --train_bitrate "$br"
done

if [ "$DATASET" = northeastern ]; then
  echo "=== 3. Merge per-condition files (Northeastern)"
  python $TL/merge_northeastern.py on_original
  python $TL/merge_northeastern.py on_compressed
fi

echo "Finished: $(date)"
