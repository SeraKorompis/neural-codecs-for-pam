#!/usr/bin/env bash
# Train and evaluate transfer-learned BirdNET-based classifiers for one dataset.
# Usage (conda environment active):
#   bash scripts/downstream/transfer_learned/run_downstream.sh <anuraset|lemur|northeastern>
# Test run into a scratch folder (config.test.yaml sets results_dir):
#   PAM_CONFIG=config.test.yaml bash scripts/downstream/transfer_learned/run_downstream.sh lemur
# Quick smoke test (two conditions only, needs PAM_CONFIG):
#   QUICK=1 PAM_CONFIG=config.test.yaml bash scripts/downstream/transfer_learned/run_downstream.sh lemur
# Needs the embeddings and, for lemur and northeastern, the split from create_temporal_split.py.
set -euo pipefail
cd "$(dirname "$0")/../../.."

DATASET="${1:?usage: run_downstream.sh <anuraset|lemur|northeastern>}"
TL=scripts/downstream/transfer_learned
TRAIN="python $TL/train_classifier.py --dataset $DATASET"
EVAL="python $TL/evaluate_classifier.py --dataset $DATASET"

RESULTS=$(python -c "from src.config import PATHS; print(PATHS['results_dir'])")
echo "Results folder: $RESULTS"

# Training and evaluation write into the results folder, so refuse to run over existing results
for scenario in on_original on_compressed; do
  f="$RESULTS/downstream/transfer_learned/$scenario/$DATASET/macro_metrics.csv"
  if [ -e "$f" ]; then
    echo "Refusing to run: $f already exists (move it aside first)." >&2
    exit 1
  fi
done

# codec and bitrate (DAC is given as the number of codebooks)
CONDITIONS=(
  "encodec 1.5" "encodec 3.0" "encodec 6.0" "encodec 12.0" "encodec 24.0"
  "dac 2" "dac 3" "dac 6" "dac 9"
  "mp3 8" "mp3 16" "mp3 24"
  "opus 8" "opus 14" "opus 24"
)

# QUICK=1 runs two conditions only, for smoke tests. Only allowed with a test config.
if [ "${QUICK:-0}" = 1 ]; then
  if [ -z "${PAM_CONFIG:-}" ]; then
    echo "QUICK=1 needs PAM_CONFIG set to a test config." >&2
    exit 1
  fi
  CONDITIONS=("encodec 6.0" "dac 9")
fi

# 1. Trained on original audio, evaluated on original and compressed audio
$TRAIN --train_source original
$EVAL --source original
for c in "${CONDITIONS[@]}"; do
  read -r src br <<< "$c"
  $EVAL --source "$src" --bitrate "$br"
done

# 2. Domain-matched: trained and evaluated on the same compressed audio
for c in "${CONDITIONS[@]}"; do
  read -r src br <<< "$c"
  $TRAIN --train_source "$src" --train_bitrate "$br"
  $EVAL --source "$src" --bitrate "$br" --train_source "$src" --train_bitrate "$br"
done

# 3. Northeastern writes one file per condition; merge them into the spreadsheets
if [ "$DATASET" = northeastern ]; then
  python $TL/merge_northeastern.py on_original
  python $TL/merge_northeastern.py on_compressed
fi