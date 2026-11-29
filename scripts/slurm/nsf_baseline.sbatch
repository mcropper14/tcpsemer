#!/bin/bash
#SBATCH -A bjdh-delta-gpu -p gpuA40x4-interactive --gpus-per-node=1 --cpus-per-task=8 --mem=48g -t 01:00:00
#SBATCH -J nsf_baseline -o results/logs/%x-%j.out
# usage: sbatch nsf_baseline.sbatch CORPUS      (full run)
#        ... nsf_baseline.sbatch smoke          (2-min clip of one meeting)
set -euo pipefail
R=${SLURM_SUBMIT_DIR:-$PWD}; C=$1
E=$(mktemp -d /tmp/nsf.XXXX); trap 'rm -rf "$E"' EXIT
export XDG_CACHE_HOME=$E/xdg TORCH_HOME=$E/torch NEMO_CACHE_DIR=$E/nemo HF_HOME=$E/hf NUMBA_CACHE_DIR=$E/numba MPLCONFIGDIR=$E/mpl PYTHONUNBUFFERED=1
bash "$R/scripts/slurm/nsf_env_build.sh" "$E"
export PATH=$E/v/bin:$PATH
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name())"
A=$R/data/audio/$C; O=$R/hyps/nsf_baseline_sessions/$C
if [ "$C" = smoke ]; then
  mkdir -p "$E/clip"; ffmpeg -loglevel error -ss 60 -t 120 -i "$R/data/audio/notsofar1_dev/MTG_30860.wav" "$E/clip/MTG_30860.wav"
  A=$E/clip; O=$E/out
elif [ "$C" = one ]; then   # one whole meeting, with diagnostics
  mkdir -p "$E/clip"; cp "$R/data/audio/notsofar1_dev/MTG_30860.wav" "$E/clip/"; A=$E/clip; O=$E/out
fi
D=; [ "$C" = one ] && D=$R/results/nsf_smoke/debug
cd "$E/repo"
time python "$R/scripts/nsf_baseline.py" --audio "$A" --out "$O" --repo "$E/repo" --models "$E/models" --work "$E/work" ${D:+--debug "$D"}
if [ "$C" = smoke ] || [ "$C" = one ]; then
  mkdir -p "$R/results/nsf_smoke"; cp "$O/MTG_30860.json" "$R/results/nsf_smoke/MTG_30860.$C.json"
else
  python "$R/scripts/nsf_baseline.py" --merge "$R/data/$C/ref.json" --out "$O" --hyp "$R/hyps/nsf_baseline/$C.json"
fi
