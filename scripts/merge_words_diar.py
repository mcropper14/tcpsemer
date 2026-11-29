"""Attach speakers to Whisper words -> SegLST hypotheses.

Each word goes to the turn it overlaps most, or the nearest turn if none.
Consecutive words of one speaker form a segment until a gap > --gap seconds.
"""
import argparse
import json
import sys
from pathlib import Path


def pick(word, turns):
    def key(t):
        ov = min(word["end"], t["end"]) - max(word["start"], t["start"])
        return ov  # negative overlap is minus the distance to the turn
    return max(turns, key=key)["speaker"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--words", required=True)
    p.add_argument("--diar", required=True)
    p.add_argument("--ref", required=True, help="used only to check session ids")
    p.add_argument("--out", required=True)
    p.add_argument("--gap", type=float, default=1.0)
    a = p.parse_args()
    sessions = {s["session_id"] for s in json.load(open(a.ref))}
    have = {f.stem for f in Path(a.words).glob("*.json")} & \
           {f.stem for f in Path(a.diar).glob("*.json")}
    if have != sessions:
        sys.exit(f"session mismatch: {sorted(have ^ sessions)}")
    segs = []
    for s in sorted(sessions):
        words = json.load(open(f"{a.words}/{s}.json"))
        turns = json.load(open(f"{a.diar}/{s}.json"))
        if not words or not turns:
            sys.exit(f"{s}: no words or no speaker turns")
        cur = None
        for w in sorted(words, key=lambda w: w["start"]):
            if not w["word"]:
                continue
            spk = pick(w, turns)
            if cur and cur["speaker"] == spk and w["start"] - cur["end_time"] <= a.gap:
                cur["words"] += " " + w["word"]
                cur["end_time"] = max(cur["end_time"], w["end"])
            else:
                cur = {"session_id": s, "speaker": spk, "start_time": w["start"],
                       "end_time": w["end"], "words": w["word"]}
                segs.append(cur)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(segs, indent=0, ensure_ascii=False), encoding="utf-8")
    print(f"{out}: {len(sessions)} sessions, {len(segs)} segments, "
          f"{sum(len(x['words'].split()) for x in segs)} words")


if __name__ == "__main__":
    main()
