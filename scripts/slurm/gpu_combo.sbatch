#!/bin/bash
#SBATCH -A bjdh-delta-gpu -p gpuA100x8-interactive --gpus-per-node=1 --cpus-per-task=8 --mem=48g -t 01:00:00
#SBATCH -J combo -o results/logs/%x-%j.out
# Embedding models, then noleak, then the other ablations. Resumable: resubmit if it times out.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
E=$(mktemp -d /tmp/combo.XXXX); trap 'rm -rf "$E"' EXIT
export HF_HOME=$E/hf UV_CACHE_DIR=$E/cache TOKENIZERS_PARALLELISM=false PYTHONPATH=$PWD PYTHONUNBUFFERED=1 PYTHONUTF8=1
uv venv -q "$E/v" --python 3.11
uv pip install -q --python "$E/v/bin/python" -r requirements.txt
PY=$E/v/bin/python
$PY -c "import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name())"
$PY scripts/ablation_models.py bge-small bge-base gte-large
$PY scripts/ablation_report.py > /dev/null
$PY scripts/noleak.py score wer chrf semdist-minilm semdist-large ctx-k3 nli
$PY scripts/noleak.py report | tee results/analysis/noleak/report.md
$PY scripts/ablation_models.py
$PY scripts/ablation_report.py
