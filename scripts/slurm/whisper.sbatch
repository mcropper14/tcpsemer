#!/bin/bash
#SBATCH -A bjdh-delta-gpu -p gpuA40x4 --gpus-per-node=1 --cpus-per-task=8 --mem=48g -t 02:00:00
#SBATCH -J whisper_nsf -o results/logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
E=$(mktemp -d /tmp/whisper.XXXX); trap 'rm -rf "$E"' EXIT
export UV_CACHE_DIR=$E/cache PYTHONUNBUFFERED=1
uv venv -q "$E/v" --python 3.11
uv pip install -q --python "$E/v/bin/python" faster-whisper nvidia-cublas-cu12 'nvidia-cudnn-cu12==9.*'
uv pip freeze --python "$E/v/bin/python" | grep -i 'whisper\|ctranslate\|nvidia'
S=$E/v/lib/python3.11/site-packages/nvidia
export LD_LIBRARY_PATH=$S/cublas/lib:$S/cudnn/lib:${LD_LIBRARY_PATH:-}
C=${1:-notsofar1_dev}
"$E/v/bin/python" scripts/asr_whisper.py --audio data/audio/$C --out hyps/whisper_words/$C
