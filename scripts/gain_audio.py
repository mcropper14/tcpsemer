"""Scale each mono 16-bit WAV to a fixed RMS (one gain per file, peaks clipped).

Quiet far-field audio (DiPCo, RMS about 0.002) makes faster-whisper's VAD drop
speech. Timing is unchanged.
"""
import argparse
import wave
from pathlib import Path

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--audio", required=True)
p.add_argument("--out", required=True)
p.add_argument("--rms", type=float, default=0.03)
a = p.parse_args()
Path(a.out).mkdir(parents=True, exist_ok=True)
for f in sorted(Path(a.audio).glob("*.wav")):
    with wave.open(str(f)) as w:
        assert w.getnchannels() == 1 and w.getsampwidth() == 2, f
        sr = w.getframerate()
        x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype("float32") / 32768
    g = a.rms / float(np.sqrt(np.mean(x ** 2)))
    y = x * g
    tmp = Path(a.out) / f"{f.stem}.part"
    with wave.open(str(tmp), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
        w.writeframes((np.clip(y, -1, 1) * 32767).astype("<i2").tobytes())
    tmp.rename(Path(a.out) / f.name)
    print(f.name, f"gain {g:.2f}", f"clipped {100 * float(np.mean(abs(y) > 1)):.4f}%", flush=True)
