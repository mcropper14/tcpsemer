#!/bin/bash
#SBATCH -A bjdh-delta-gpu -p gpuA40x4 --gpus-per-node=1 --cpus-per-task=8 --mem=48g -t 02:00:00
#SBATCH -J pyannote -o results/logs/%x-%j.out
# usage: sbatch diarize.sbatch CORPUS   (needs `hf auth login`)
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"; C=$1
E=$(mktemp -d /tmp/pyannote.XXXX); trap 'rm -rf "$E"' EXIT
export UV_CACHE_DIR=$E/cache PYTHONUNBUFFERED=1 PYANNOTE_METRICS_ENABLED=0
uv venv -q "$E/v" --python 3.11
uv pip install -q --python "$E/v/bin/python" 'pyannote.audio>=4,<5' soundfile
uv pip freeze --python "$E/v/bin/python" | grep -i '^pyannote\|^torch'
"$E/v/bin/python" scripts/diarize_pyannote.py --audio data/audio/$C --out hyps/pyannote_turns/$C
