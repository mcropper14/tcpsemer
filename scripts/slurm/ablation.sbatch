#!/bin/bash
#SBATCH -A bjdh-delta-gpu -p gpuA100x4-interactive --gpus-per-node=1 --cpus-per-task=8 --mem=48g -t 01:00:00
#SBATCH -J ablation -o results/logs/%x-%j.out
# Resumable: resubmit until ALL DONE.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
E=$(mktemp -d /tmp/abl.XXXX); trap 'rm -rf "$E"' EXIT
export HF_HOME=$E/hf UV_CACHE_DIR=$E/cache TOKENIZERS_PARALLELISM=false PYTHONPATH=$PWD PYTHONUNBUFFERED=1 PYTHONUTF8=1
uv venv -q "$E/v" --python 3.11
uv pip install -q --python "$E/v/bin/python" torch -r requirements.txt
"$E/v/bin/python" -c "import torch; print(torch.__version__, torch.cuda.is_available())"
"$E/v/bin/python" scripts/ablation_models.py
"$E/v/bin/python" scripts/ablation_report.py
