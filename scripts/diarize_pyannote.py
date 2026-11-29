"""pyannote community-1 diarization: {out}/{session}.json, [{speaker,start,end}].

Stores the exclusive diarization (one speaker at a time), which is what word
assignment needs. The speaker count is estimated, never taken from the refs.
"""
import argparse
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--audio", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--model", default="pyannote/speaker-diarization-community-1")
    p.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    p.add_argument("--threads", type=int, default=0, help="CPU threads (0: library default)")
    p.add_argument("--sessions", nargs="+", help="only these sessions (default: all)")
    a = p.parse_args()
    import soundfile as sf
    import torch
    from pyannote.audio import Pipeline
    if a.threads:
        torch.set_num_threads(a.threads)
    pipe = Pipeline.from_pretrained(a.model).to(torch.device(a.device))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for wav in sorted(Path(a.audio).glob("*.wav")):
        if a.sessions and wav.stem not in a.sessions:
            continue
        dest = out / f"{wav.stem}.json"
        if dest.exists():
            continue
        x, sr = sf.read(wav, dtype="float32", always_2d=True)
        res = pipe({"waveform": torch.from_numpy(x.T.copy()), "sample_rate": sr})
        turns = [{"speaker": s, "start": t.start, "end": t.end} for t, _, s in
                 res.exclusive_speaker_diarization.itertracks(yield_label=True)]
        tmp = dest.with_suffix(".part")
        tmp.write_text(json.dumps(turns))
        tmp.rename(dest)
        print(wav.stem, len({t["speaker"] for t in turns}), "speakers", flush=True)


if __name__ == "__main__":
    main()
