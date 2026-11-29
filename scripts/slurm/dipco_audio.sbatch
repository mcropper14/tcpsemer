#!/bin/bash
#SBATCH -A bjdh-delta-cpu -p cpu --cpus-per-task=2 --mem=4g -t 03:00:00
#SBATCH -J dipco_audio -o results/logs/%x-%j.out
# Keep one far-field channel (array U01, channel 1) per DiPCo session.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"; mkdir -p data/audio/dipco
T=data/raw/dipco/audio_tmp; mkdir -p $T
curl -sSL --fail --retry 3 https://zenodo.org/api/records/8122551/files/DipCo.tgz/content | tar xzf - -C $T --wildcards '*/S[0-9][0-9]_U01.CH1.wav'
find $T -name 'S[0-9][0-9]_U01.CH1.wav' | while read -r f; do b=$(basename "$f"); mv "$f" "data/audio/dipco/${b%%_*}.wav"; done
ls -l data/audio/dipco
test "$(ls data/audio/dipco/S*.wav | wc -l)" = 10
