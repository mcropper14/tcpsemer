#!/bin/bash
#SBATCH -A bjdh-delta-cpu -p cpu-interactive --cpus-per-task=64 --mem=100g -t 01:00:00
#SBATCH -J noleak -o results/logs/%x-%j.out
# Run after `python3 scripts/noleak.py make`. Resumable: resubmit until ALL DONE.
# NLI is last: it is slow (about 18 min per variant), the rest are quick.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
E=$(mktemp -d /tmp/noleak.XXXX); trap 'rm -rf "$E"' EXIT
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK TOKENIZERS_PARALLELISM=false UV_CACHE_DIR=$E/cache PYTHONPATH=$PWD PYTHONUNBUFFERED=1 PYTHONUTF8=1
uv venv -q "$E/v" --python 3.11
uv pip install -q --python "$E/v/bin/python" torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
uv pip install -q --python "$E/v/bin/python" -r requirements.txt
"$E/v/bin/python" scripts/noleak.py score wer chrf semdist-minilm semdist-large ctx-k3 nli
"$E/v/bin/python" scripts/noleak.py report | tee results/analysis/noleak/report.md
