"""Do extra hypothesis words come from another speaker? -> results/analysis/leakage.md/.json

Uses the _lower pairs (same text form as lower-cased references). Extra = runs of
>= 2 hypothesis words not matched to the reference (difflib). A bigram in such a
run is "explained" if another speaker's reference segment near the utterance
(+-2 s) contains it. Chance: the same test on a window of the same length moved
60-180 s away in the same meeting (mean of valid shifts). Matching is lexical, so
this is an estimate.
"""
import difflib, json, re
import numpy as np
from ratings import load
F = "results/notsofar1_dev/pyannote_whisper_lower"
R, d = load(F)
nrm = lambda t: re.sub(r"[.?!,]", "", t.lower()).split()
seg = {}
for s in json.load(open("data/notsofar1_dev/ref.json")):
    seg.setdefault(s["session_id"], []).append((float(s["start_time"]), float(s["end_time"]), str(s["speaker"]), nrm(s["words"])))
def big(sid, spk, a, b):
    out = set()
    for st, et, sp, w in seg[sid]:
        if sp != spk and st < b and et > a: out |= set(zip(w, w[1:]))
    return out
I, rows = [], []
tot = hit = ch = 0
for i, r in enumerate(R):
    if r["kind"] != "utt" or not r["hyp_text"].strip(): continue
    rf, hy = r["ref_text"].split(), r["hyp_text"].split()
    ex = []
    for tag, a1, a2, b1, b2 in difflib.SequenceMatcher(None, rf, hy, autojunk=False).get_opcodes():
        if tag in ("insert", "replace") and b2 - b1 >= 2: ex += list(zip(hy[b1:b2], hy[b1+1:b2]))
    sid, spk = r["session_id"], str(r["speaker"]); a, b = r["start_time"] - 2, r["end_time"] + 2
    end = max(s[1] for s in seg[sid])
    near = big(sid, spk, a, b); h = sum(x in near for x in ex)
    sh = [big(sid, spk, a + o, b + o) for o in (-180, -120, -60, 60, 120, 180) if a + o >= 0 and b + o <= end]
    I.append(i); rows.append((len(ex), h, np.mean([sum(x in z for x in ex) for z in sh]) if sh and ex else np.nan, len(rf)))
E = np.array(rows, float); I = np.array(I)
v = (E[:, 0] > 0) & ~np.isnan(E[:, 2])
o = {"utts": len(I), "utts_with_extra": int((E[:, 0] > 0).sum()), "extra_bigrams": int(E[:, 0].sum()),
     "explained": E[:, 1].sum() / E[:, 0].sum(),
     "matched_subset": {"n": int(v.sum()), "explained": E[v, 1].sum() / E[v, 0].sum(), "chance": E[v, 2].sum() / E[v, 0].sum()},
     "utts_with_leak": int((E[:, 1] > 0).sum())}
g = {"no extra run": E[:, 0] == 0, "extra, none explained": (E[:, 0] > 0) & (E[:, 1] == 0), "extra, some explained": E[:, 1] > 0}
L = ["# Cross-speaker leakage", "", "```", json.dumps(o, indent=1), "```", "", "Mean d (unweighted) by group:", "",
     "| scorer | " + " | ".join(f"{k} (n={int(m.sum())})" for k, m in g.items()) + " |", "|---|" + "---|" * 3]
o["groups"] = {k: {n: float(np.mean(np.array(x, float)[I][m])) for n, x in d.items()} for k, m in g.items()}
for n in d: L.append(f"| {n} | " + " | ".join(f"{o['groups'][k][n]:.3f}" for k in g) + " |")
nli = np.array(d["nli"], float)[I]; w = E[:, 3]
L += ["", "Share of NLI error mass (sum n_ref*d over utterances with hypothesis) in utterances with a leaked bigram: "
      f"{100 * (w * nli)[g['extra, some explained']].sum() / (w * nli).sum():.1f}% (those utterances hold {100 * w[g['extra, some explained']].sum() / w.sum():.1f}% of the words)",
      "", "Same quantity for WER: %.1f%%" % (100 * (w * np.array(d["wer"], float)[I])[g["extra, some explained"]].sum() / (w * np.array(d["wer"], float)[I]).sum())]
open("results/analysis/leakage.md", "w").write("\n".join(L)); json.dump(o, open("results/analysis/leakage.json", "w"), indent=1)
