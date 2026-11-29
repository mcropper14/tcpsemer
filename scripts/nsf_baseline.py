"""Run the NOTSOFAR-1 baseline (single-channel CSS + Whisper + word NMESC) on our audio.

Run from the baseline repo's environment (see scripts/slurm/nsf_env_build.sh).
Writes {out}/{session}.json per recording (SegLST, session_id = wav stem, text
not normalized) and skips recordings already done. --merge REF writes one
hypothesis file and fails if the sessions do not match the reference.
"""
import argparse
import json
import sys
import urllib.request
from pathlib import Path

HF = "https://huggingface.co"
REPO = "datasets/microsoft/NOTSOFAR"
CKPT = "css-models/notsofar/conformer1.0/sc"


def fetch_models(dest):
    api = f"{HF}/api/{REPO}/tree/main/{CKPT}?recursive=true"
    files = [f for f in json.load(urllib.request.urlopen(api)) if f["type"] == "file"]
    if not files:
        sys.exit("no CSS model files found")
    for f in files:
        p = Path(dest) / f["path"]
        if p.exists() and p.stat().st_size == f["size"]:
            continue
        p.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(f"{HF}/{REPO}/resolve/main/{f['path']}", p)
    return str(Path(dest) / "css-models")


def run(a):
    sys.path.insert(0, a.repo)
    import pandas as pd
    from asr.asr import asr_inference
    from css.css import css_inference
    from diarization.diarization import diarization_inference
    from inference_pipeline.inference import InferenceCfg
    from utils.conf import load_yaml_to_dataclass
    cfg = load_yaml_to_dataclass(f"{a.repo}/configs/inference/inference_v1.yaml", InferenceCfg)
    if a.whisper:
        cfg.asr.model_name = a.whisper
    models = fetch_models(a.models)
    if a.debug:
        import numpy as np
        import diarization.word_based_diarization as wbd
        orig = wbd.run_clustering

        def spy(aff, *args, **kw):
            lab = orig(aff, *args, **kw)
            Path(a.debug).mkdir(parents=True, exist_ok=True)
            np.savez_compressed(f"{a.debug}/affinity.npz", aff=aff.float().cpu().numpy(),
                                labels=lab.cpu().numpy())
            print("AFFINITY", aff.dtype, tuple(aff.shape), "finite", bool(aff.isfinite().all()),
                  "mean", float(aff.float().mean()), "labels", lab.unique().tolist(), flush=True)
            return lab
        wbd.run_clustering = spy
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for wav in sorted(Path(a.audio).glob("*.wav")):
        dest = out / f"{wav.stem}.json"
        if dest.exists():
            continue
        s = pd.Series({"session_id": f"singlechannel/{wav.stem}", "meeting_id": wav.stem,
                       "is_mc": False, "is_close_talk": False,
                       "wav_file_names": [str(wav.resolve())]})
        s = css_inference(a.work, models, s, cfg.css, False)
        seg = asr_inference(a.work, s, cfg.asr, False)
        seg = diarization_inference(a.work, seg, cfg.diarization, False)
        rows = [{"session_id": wav.stem, "speaker": str(r.speaker_id),
                 "start_time": round(float(r.start_time), 3),
                 "end_time": round(float(r.end_time), 3), "words": r.text.strip()}
                for r in seg.itertuples() if r.text.strip()]
        tmp = dest.with_suffix(".part")
        tmp.write_text(json.dumps(rows, ensure_ascii=False, indent=0), encoding="utf-8")
        tmp.rename(dest)
        print("DONE", wav.stem, len(rows), "segments",
              len({r["speaker"] for r in rows}), "speakers", flush=True)


def merge(a):
    want = {s["session_id"] for s in json.loads(Path(a.merge).read_text(encoding="utf-8"))}
    files = {f.stem: f for f in Path(a.out).glob("*.json")}
    if set(files) != want:
        sys.exit(f"session mismatch: {sorted(set(files) ^ want)}")
    rows = [r for s in sorted(files) for r in json.loads(files[s].read_text(encoding="utf-8"))]
    Path(a.hyp).parent.mkdir(parents=True, exist_ok=True)
    Path(a.hyp).write_text(json.dumps(rows, ensure_ascii=False, indent=0), encoding="utf-8")
    print(f"{a.hyp}: {len(files)} sessions, {len(rows)} segments")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--audio")
    p.add_argument("--out", required=True, help="per-session directory")
    p.add_argument("--repo")
    p.add_argument("--models")
    p.add_argument("--work", help="scratch for separated audio (node-local)")
    p.add_argument("--whisper", help="override the model, e.g. tiny for a test")
    p.add_argument("--debug", help="directory for the speaker-affinity matrix")
    p.add_argument("--merge", metavar="REF")
    p.add_argument("--hyp")
    a = p.parse_args()
    merge(a) if a.merge else run(a)
