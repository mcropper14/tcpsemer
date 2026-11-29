"""Shared helpers for the scripts/prep_{corpus}.py reference converters.

Every converter produces the same outputs under data/{corpus}/:

    ref.json        SegLST references (one dict per utterance)
    stats.tsv       per-session duration, speakers, words, overlap ratio
    uem.txt         (only where the corpus defines scoring regions)

Text is kept as transcribed (case, punctuation). Normalisation happens at
scoring time via --normalizer, so Experiment 3 (§6) can compare normalisers
on the same refs.
"""
import json
import urllib.request
from pathlib import Path


def fetch(url, dest, force=False):
    """Download url to dest unless it already exists. Returns dest."""
    dest = Path(dest)
    if dest.exists() and not force:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
        f.write(r.read())
    tmp.rename(dest)
    return dest


def clean_segments(segments):
    """Drop empty utterances, fix inverted times, sort by (session, start)."""
    out = []
    for s in segments:
        words = " ".join(s["words"].split())
        if not words:
            continue
        start, end = float(s["start_time"]), float(s["end_time"])
        if end < start:
            start, end = end, start
        out.append({"session_id": str(s["session_id"]),
                    "speaker": str(s["speaker"]),
                    "start_time": round(start, 3),
                    "end_time": round(end, 3),
                    "words": words})
    out.sort(key=lambda s: (s["session_id"], s["start_time"], s["speaker"]))
    return out


def overlap_ratio(segs):
    """Fraction of speech time during which two or more speakers talk.

    Computed per speaker on the union of their segments, so a speaker's own
    back-to-back segments never count as overlap.
    """
    events = []
    for spk in {s["speaker"] for s in segs}:
        iv = sorted((s["start_time"], s["end_time"]) for s in segs
                    if s["speaker"] == spk)
        merged = []
        for a, b in iv:
            if merged and a <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], b)
            else:
                merged.append([a, b])
        for a, b in merged:
            events += [(a, 1), (b, -1)]
    events.sort(key=lambda e: (e[0], e[1]))
    active, prev, speech, overlap = 0, None, 0.0, 0.0
    for t, d in events:
        if prev is not None and active > 0:
            speech += t - prev
            if active > 1:
                overlap += t - prev
        active += d
        prev = t
    return overlap / speech if speech else 0.0


def session_stats(segments, durations=None):
    durations = durations or {}
    rows = []
    for sess in sorted({s["session_id"] for s in segments}):
        segs = [s for s in segments if s["session_id"] == sess]
        dur = durations.get(sess, max(s["end_time"] for s in segs))
        rows.append({
            "session_id": sess,
            "duration_min": round(dur / 60, 2),
            "speakers": len({s["speaker"] for s in segs}),
            "utterances": len(segs),
            "words": sum(len(s["words"].split()) for s in segs),
            "overlap_ratio": round(overlap_ratio(segs), 4),
        })
    return rows


def write_outputs(segments, out_dir, durations=None, uem=None):
    """Write ref.json, stats.tsv and (optionally) uem.txt; print a summary."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    segments = clean_segments(segments)
    with open(out_dir / "ref.json", "w") as f:
        f.write("[\n" + ",\n".join(json.dumps(s, ensure_ascii=False)
                                    for s in segments) + "\n]\n")
    rows = session_stats(segments, durations)
    cols = list(rows[0])
    with open(out_dir / "stats.tsv", "w") as f:
        f.write("\t".join(cols) + "\n")
        for r in rows:
            f.write("\t".join(str(r[c]) for c in cols) + "\n")
    if uem:
        with open(out_dir / "uem.txt", "w") as f:
            for sess, (a, b) in sorted(uem.items()):
                f.write(f"{sess} 1 {a:.3f} {b:.3f}\n")
    hours = sum(r["duration_min"] for r in rows) / 60
    print(f"{out_dir}: {len(rows)} sessions, {len(segments)} utterances, "
          f"{sum(r['words'] for r in rows)} words, {hours:.2f} h")
    return segments
