#!/bin/bash
#SBATCH -A bjdh-delta-cpu -p cpu-interactive --cpus-per-task=64 --mem=64g -t 01:00:00
#SBATCH -J asr_diar_cpu -o results/logs/%x-%j.out
# CPU fallback for whisper.sbatch + diarize.sbatch. Finished sessions are skipped: resubmit to continue.
# Writes to separate *_cpu folders so int8 CPU output is never mixed with float16 GPU output.
# usage: sbatch asr_diar_cpu.sbatch whisper|diar|both CORPUS [SESSION...]
# pyannote needs `hf auth login`
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"; M=$1; C=$2; shift 2
case $M in whisper|diar|both) ;; *) echo "mode must be whisper, diar or both"; exit 2;; esac
E=$(mktemp -d /tmp/asrcpu.XXXX); trap 'rm -rf "$E"' EXIT
N=$SLURM_CPUS_PER_TASK
export UV_CACHE_DIR=$E/cache PYTHONUNBUFFERED=1 PYANNOTE_METRICS_ENABLED=0 OMP_NUM_THREADS=$N PYTHONUTF8=1
A=(--device cpu --threads "$N"); [ $# -gt 0 ] && A+=(--sessions "$@")
if [ "$M" != diar ]; then
  uv venv -q "$E/w" --python 3.11
  uv pip install -q --python "$E/w/bin/python" faster-whisper
  time "$E/w/bin/python" scripts/asr_whisper.py --audio data/audio/$C --out hyps/whisper_words_cpu/$C "${A[@]}"
fi
if [ "$M" != whisper ]; then
  uv venv -q "$E/d" --python 3.11
  uv pip install -q --python "$E/d/bin/python" torch torchaudio --index-url https://download.pytorch.org/whl/cpu
  uv pip install -q --python "$E/d/bin/python" 'pyannote.audio>=4,<5' soundfile
  time "$E/d/bin/python" scripts/diarize_pyannote.py --audio data/audio/$C --out hyps/pyannote_turns_cpu/$C "${A[@]}"
fi
