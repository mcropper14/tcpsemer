#!/bin/bash
#SBATCH -A bjdh-delta-gpu -p gpuA100x4-interactive --gpus-per-node=1 -c 8 --mem=48g -t 01:00:00
#SBATCH -J dipco_gain -o results/logs/%x-%j.out
# DiPCo Whisper + pyannote on audio already boosted by scripts/gain_audio.py.
# Outputs use the corpus name dipco_gain; the original dipco outputs are untouched.
cd "$SLURM_SUBMIT_DIR"; rc=0
bash scripts/slurm/whisper.sbatch dipco_gain || rc=1
bash scripts/slurm/diarize.sbatch dipco_gain || rc=1
exit $rc
