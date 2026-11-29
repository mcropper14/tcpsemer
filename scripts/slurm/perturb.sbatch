#!/bin/bash
#SBATCH -A bjdh-delta-cpu -p cpu --cpus-per-task=32 --mem=64g -t 08:00:00
#SBATCH -J semscore_perturb -o results/logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
E=$(mktemp -d /tmp/semscore.XXXX); trap 'rm -rf "$E"' EXIT
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK TOKENIZERS_PARALLELISM=false UV_CACHE_DIR=$E/cache PYTHONPATH=$PWD PYTHONUNBUFFERED=1
uv venv -q "$E/v" --python 3.11
uv pip install -q --python "$E/v/bin/python" torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
uv pip install -q --python "$E/v/bin/python" -r requirements.txt
PY=$E/v/bin/python
$PY -c "import torch; print(torch.__version__, torch.cuda.is_available())"
$PY -m pytest -q -p no:cacheprovider || echo "PYTEST FAILED"
# perturb.py expects lower case without punctuation
$PY scripts/run_all.py --corpus notsofar1_dev --system refonly --hyp data/notsofar1_dev/ref.json --scorers wer --normalizer 'lower,rm(.?!,)'
mkdir -p results/perturb_v2 results/perturb_v2_draftpara
# v2: checked paraphrases only. draftpara: PRELIMINARY, includes unchecked paraphrases
P=annotations/paraphrases_draft.jsonl
$PY scripts/perturbations.py make --pairs results/notsofar1_dev/refonly/pairs.json --out results/perturb_v2/perturbed.jsonl --paraphrases $P
$PY scripts/perturbations.py make --pairs results/notsofar1_dev/refonly/pairs.json --out results/perturb_v2_draftpara/perturbed.jsonl --paraphrases $P --include-unchecked
for d in perturb_v2_draftpara perturb_v2; do
  $PY scripts/perturbations.py sheet --set results/$d/perturbed.jsonl --out results/$d/spot_check.csv
  $PY scripts/perturbations.py score --set results/$d/perturbed.jsonl --out results/$d --scorers all
done
for c in notsofar1_dev dipco ami; do echo "self-check $c"; $PY -m tcpsemer -r data/$c/ref.json -h data/$c/ref.json; done
