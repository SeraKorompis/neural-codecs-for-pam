#!/bin/bash
# Submit the BirdNET evaluation job. Run from the repository root.
#
#   bash scripts/downstream/pretrained/birdnet/jobs/submit_birdnet_evaluation.sh
#
# Test run into a scratch folder (after the QUICK detection run has finished):
#   QUICK=1 PAM_CONFIG=config.test.yaml bash scripts/downstream/pretrained/birdnet/jobs/submit_birdnet_evaluation.sh
# QUICK=1 evaluates the original audio and MP3 at 8 kbps only.
#
# Optional environment variables:
#   CODECS="original encodec dac mp3 opus"   conditions to evaluate
#   BITRATES=8                               one bitrate to evaluate (default: all)
#   QUICK=1                                  small test run (needs PAM_CONFIG)
#   PAM_CONFIG=config.test.yaml              alternative config, passed on to the job
#   WALLTIME=12:00:00
#   CONDA_ENV=conda-birdnet-env
#   DRY_RUN=1                                print the qsub command without submitting

CODECS="${CODECS:-original encodec dac mp3 opus}"
WALLTIME="${WALLTIME:-12:00:00}"
JOB="scripts/downstream/pretrained/birdnet/jobs/run_birdnet_evaluation.sh"

# Test runs must never use the real config
if [[ "${QUICK:-0}" == 1 ]]; then
    [[ -z "$PAM_CONFIG" ]] && { echo "QUICK=1 needs PAM_CONFIG set to a test config."; exit 1; }
    CODECS="original mp3"
    BITRATES="8"
    WALLTIME="01:00:00"
fi

mkdir -p logs
vars="CODECS=${CODECS// /:}"
[[ -n "$BITRATES" ]]   && vars+=",BITRATES=$BITRATES"
[[ -n "$CONDA_ENV" ]]  && vars+=",CONDA_ENV=$CONDA_ENV"
[[ -n "$PAM_CONFIG" ]] && vars+=",PAM_CONFIG=$PAM_CONFIG"

cmd=(qsub -N eval_birdnet -l "walltime=$WALLTIME" -l "select=1:ncpus=4:mem=16gb"
     -o logs/eval_birdnet.out -e logs/eval_birdnet.err -v "$vars" "$JOB")

if [[ -n "$DRY_RUN" ]]; then echo "${cmd[*]}"; else "${cmd[@]}"; fi