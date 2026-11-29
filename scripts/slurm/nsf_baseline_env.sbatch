#!/bin/bash
#SBATCH -A bjdh-delta-cpu -p cpu-interactive --cpus-per-task=8 --mem=32g -t 00:45:00
#SBATCH -J nsf_env -o results/logs/%x-%j.out
# Does the NOTSOFAR-1 baseline environment build and import? Fails if not.
set -euxo pipefail
R=${SLURM_SUBMIT_DIR:-$PWD}
E=$(mktemp -d /tmp/nsf.XXXX); trap 'rm -rf "$E"' EXIT
bash "$R/scripts/slurm/nsf_env_build.sh" "$E"
cd "$E/repo"
"$E/v/bin/python" -c "import torch, nemo.collections.asr, whisper; from inference_pipeline.inference import inference_pipeline; print('IMPORT OK', torch.__version__)"
uv pip freeze --python "$E/v/bin/python" > "$R/results/logs/nsf_env_freeze.txt"
