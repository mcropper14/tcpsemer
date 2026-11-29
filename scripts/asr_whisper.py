"""Whisper word timestamps per session (no speakers yet).

Writes {out}/{session}.json: [{"word", "start", "end", "prob"}, ...].
Diarization is attached in a separate step.
"""
import argparse
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--audio", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--model", default="large-v3")
    p.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    p.add_argument("--threads", type=int, default=0, help="CPU threads (0: library default)")
    p.add_argument("--sessions", nargs="+", help="only these sessions (default: all)")
    p.add_argument("--compute-type", help="default: float16 on cuda, int8 on cpu")
    a = p.parse_args()
    from faster_whisper import WhisperModel
    model = WhisperModel(a.model, device=a.device, cpu_threads=a.threads,
                         compute_type=a.compute_type or
                         ("float16" if a.device == "cuda" else "int8"))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for wav in sorted(Path(a.audio).glob("*.wav")):
        if a.sessions and wav.stem not in a.sessions:
            continue
        dest = out / f"{wav.stem}.json"
        if dest.exists():
            continue
        segs, _ = model.transcribe(str(wav), language="en", beam_size=5,
                                   word_timestamps=True, vad_filter=True,
                                   condition_on_previous_text=False)
        words = [{"word": w.word.strip(), "start": round(w.start, 3),
                  "end": round(w.end, 3), "prob": round(w.probability, 4)}
                 for s in segs for w in s.words]
        tmp = dest.with_suffix(".part")
        tmp.write_text(json.dumps(words))
        tmp.rename(dest)
        print(wav.stem, len(words), flush=True)


if __name__ == "__main__":
    main()
