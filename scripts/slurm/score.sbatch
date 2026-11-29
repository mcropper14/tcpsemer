#!/bin/bash
#SBATCH -A bjdh-delta-cpu -p cpu --cpus-per-task=32 --mem=64g -t 08:00:00
#SBATCH -J score -o results/logs/%x-%j.out
# usage: sbatch score.sbatch CORPUS
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"; C=$1
E=$(mktemp -d /tmp/score.XXXX); trap 'rm -rf "$E"' EXIT
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK TOKENIZERS_PARALLELISM=false UV_CACHE_DIR=$E/cache PYTHONPATH=$PWD PYTHONUNBUFFERED=1
uv venv -q "$E/v" --python 3.11
uv pip install -q --python "$E/v/bin/python" torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
uv pip install -q --python "$E/v/bin/python" -r requirements.txt
PY=$E/v/bin/python
$PY scripts/merge_words_diar.py --words hyps/whisper_words/$C --diar hyps/pyannote_turns/$C --ref data/$C/ref.json --out hyps/pyannote_whisper/$C.json
$PY scripts/run_all.py --corpus $C --system pyannote_whisper --scorers all
$PY scripts/run_all.py --corpus $C --system pyannote_whisper --scorers all --normalizer 'lower,rm(.?!,)' --tag _lower
for t in "" _lower; do $PY scripts/agreement.py results/$C/pyannote_whisper$t --a wer --b semdist-minilm; done
