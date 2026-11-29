#!/bin/bash
#SBATCH -A bjdh-delta-cpu -p cpu-interactive --cpus-per-task=64 --mem=100g -t 01:00:00
#SBATCH -J score_sys -o results/logs/%x-%j.out
# Resumable scoring for the 1-hour queue: finished scorer files are skipped, so
# resubmit until the log says ALL DONE.
# usage: sbatch score_sys.sbatch SYSTEM CORPUS...   (nsf_baseline: hyps/ file comes from nsf_baseline.sbatch)
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
[ $# -gt 1 ] || { echo "usage: score_sys.sbatch SYSTEM CORPUS..."; exit 2; }
E=$(mktemp -d /tmp/score.XXXX); trap 'rm -rf "$E"' EXIT
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK TOKENIZERS_PARALLELISM=false UV_CACHE_DIR=$E/cache PYTHONPATH=$PWD PYTHONUNBUFFERED=1 PYTHONUTF8=1
set -e
uv venv -q "$E/v" --python 3.11
uv pip install -q --python "$E/v/bin/python" torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
uv pip install -q --python "$E/v/bin/python" -r requirements.txt
uv pip install -q --python "$E/v/bin/python" jiwer==3.0.0 'regex>=2025.10.22' more-itertools==10.2.0 lhotse==1.33.0 urllib3 requests
uv pip install -q --python "$E/v/bin/python" --no-deps "chime-utils @ git+https://github.com/chimechallenge/chime-utils@152882404f572d40769ef02bf91c5a9a9cfc9c78"
set +e
PY=$E/v/bin/python; S=$1; shift; left=0
valid() { $PY -c 'import json,sys; json.load(open(sys.argv[1]))' "$1" 2>/dev/null; }
NAMES=$($PY -c 'from semscore.scorers import REGISTRY as R; print(*sorted(R, key=lambda n: n != "wer"))') || exit 1
for C in "$@"; do
  if [ "$C" = toy ]; then
    ref=examples/ref.json hyp=examples/hyp.json; root=results/_toy_resume_test
  else
    ref=data/$C/ref.json hyp=hyps/$S/$C.json; root=results
    if ! valid "$hyp"; then
      [ "$S" = pyannote_whisper ] && $PY scripts/merge_words_diar.py --words hyps/whisper_words/$C --diar hyps/pyannote_turns/$C --ref "$ref" --out "$hyp" || { echo "NOT READY $C"; left=1; continue; }
    fi
  fi
  for tag in _chime8 "" _lower; do
    case "$tag" in _lower) norm=(--normalizer 'lower,rm(.?!,)');; _chime8) norm=(--normalizer chime8);; *) norm=();; esac
    out=$root/$C/$S$tag
    re=(); { valid "$out/pairs.json" && valid "$out/baselines.json"; } || re=(--realign)
    for n in $NAMES; do
      valid "$out/$n.json" && { echo "SKIP $out/$n"; continue; }
      $PY scripts/run_all.py --corpus "$C" --system $S --ref "$ref" --hyp "$hyp" --out "$root" --scorers "$n" "${norm[@]}" --tag "$tag" "${re[@]}" || { echo "FAILED $out/$n"; left=1; continue; }
      re=()
    done
    $PY scripts/agreement.py "$out" --a wer --b semdist-minilm || { echo "FAILED agreement $out"; left=1; }
  done
done
[ $left = 0 ] && echo "ALL DONE" || { echo "INCOMPLETE: resubmit"; exit 1; }
