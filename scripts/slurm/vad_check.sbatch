#!/bin/bash
#SBATCH -A bjdh-delta-cpu -p cpu-interactive --cpus-per-task=8 --mem=16g -t 00:20:00
#SBATCH -J vad_check -o results/logs/%x-%j.out
# How much DiPCo speech does faster-whisper's VAD keep, as is and after gain?
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
E=$(mktemp -d /tmp/vad.XXXX); trap 'rm -rf "$E"' EXIT
export UV_CACHE_DIR=$E/cache
uv venv -q "$E/v" --python 3.11
uv pip install -q --python "$E/v/bin/python" faster-whisper==1.2.1
"$E/v/bin/python" - <<'P'
import glob, os, numpy as np
from faster_whisper.audio import decode_audio
from faster_whisper.vad import get_speech_timestamps, VadOptions
print("session seconds rms p99.9 | VAD seconds kept: as-is, then gain to rms .01/.03/.06")
for c in ("dipco", "notsofar1_dev"):
    for f in sorted(glob.glob(f"data/audio/{c}/*.wav"))[:10]:
        x = decode_audio(f); rms = float(np.sqrt((x**2).mean())); out = []
        for t in (None, .01, .03, .06):
            y = x if t is None else np.clip(x * (t / rms), -1, 1)
            out.append(round(sum(s["end"] - s["start"] for s in get_speech_timestamps(y, VadOptions())) / 16000))
        print(os.path.basename(f), round(len(x)/16000), round(rms, 5), round(float(np.quantile(abs(x), .999)), 4), "|", *out, flush=True)
P
