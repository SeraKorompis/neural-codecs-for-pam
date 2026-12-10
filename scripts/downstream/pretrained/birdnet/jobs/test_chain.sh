#!/usr/bin/env bash
#PBS -N birdnet_test_chain
#PBS -l select=1:ncpus=4:mem=16gb
#PBS -l walltime=04:00:00
#PBS -j oe
set -euo pipefail
cd "${PBS_O_WORKDIR:?run with qsub from the repo root}"
: "${PAM_CONFIG:?PAM_CONFIG must point to a test config}"
export PAM_CONFIG
JOBS=scripts/downstream/pretrained/birdnet/jobs

eval "$(${HOME}/miniforge3/bin/conda shell.bash hook)"
conda activate conda-codec-env-test

# Log into the test results folder (never the real one, PAM_CONFIG is required above)
RESULTS=$(python -c "from src.config import PATHS; print(PATHS['results_dir'])")
mkdir -p "$RESULTS/logs"
LOG="$RESULTS/logs/birdnet_test_chain_${PBS_JOBID:-manual}.log"
exec > >(tee -a "$LOG") 2>&1

echo "Started: $(date)"
echo "Log file: $LOG"
python -c "from src.config import PATHS; print(PATHS)"

echo "=== 1. Reconstruction: $(date)"
python -u scripts/reconstruction/run_benchmark.py --dataset northeastern_birds --codec mp3 --bitrates 8 --device cpu --mode test

ulimit -n 65536; echo "open files limit: $(ulimit -n)"
echo "=== 2. Detection: $(date)"
CONDA_ENV=conda-birdnet-env-test CODECS=mp3 BITRATES=8 N_FILES=3 bash $JOBS/run_birdnet_detection.sh
test -s "$RESULTS/downstream/pretrained/birdnet/raw/detections_reconstructed_lowthresh.csv" || { echo "Detection produced no output" >&2; exit 1; }

echo "=== 3. Evaluation: $(date)"
CONDA_ENV=conda-birdnet-env-test CODECS="original mp3" BITRATES=8 bash $JOBS/run_birdnet_evaluation.sh

echo "Chain finished: $(date)"
