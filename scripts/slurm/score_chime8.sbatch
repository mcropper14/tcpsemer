#!/bin/bash
#SBATCH -A bjdh-delta-cpu -p cpu --cpus-per-task=32 --mem=64g -t 08:00:00
#SBATCH -J score_chime8 -o results/logs/%x-%j.out
# usage: sbatch score.sbatch CORPUS
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"; C=$1
E=$(mktemp -d /tmp/score.XXXX); trap 'rm -rf "$E"' EXIT
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK TOKENIZERS_PARALLELISM=false UV_CACHE_DIR=$E/cache PYTHONPATH=$PWD PYTHONUNBUFFERED=1
uv venv -q "$E/v" --python 3.11
uv pip install -q --python "$E/v/bin/python" torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
uv pip install -q --python "$E/v/bin/python" -r requirements.txt
uv pip install -q --python "$E/v/bin/python" jiwer==3.0.0 regex==2023.12.25 more-itertools==10.2.0 lhotse==1.33.0 urllib3 requests
uv pip install -q --python "$E/v/bin/python" --no-deps "chime-utils @ git+https://github.com/chimechallenge/chime-utils@152882404f572d40769ef02bf91c5a9a9cfc9c78"
PY=$E/v/bin/python
$PY scripts/run_all.py --corpus $C --system pyannote_whisper --scorers all --normalizer chime8 --tag _chime8
for t in _chime8; do $PY scripts/agreement.py results/$C/pyannote_whisper$t --a wer --b semdist-minilm; done
