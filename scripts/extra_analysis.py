"""Short replies, overlap, normalization change, disagreement candidates.

    python3 scripts/extra_analysis.py CORPUS SYSTEM    -> results/analysis/{CORPUS}_{SYSTEM}.md
"""
import json
import sys

import numpy as np

from ratings import load

C, S = sys.argv[1:3]
B = f"results/{C}/{S}"
R, d = load(B + "_chime8")
rng = np.random.default_rng(0)
out = []
P = lambda s="": out.append(s)
A = {k: np.array([np.nan if x is None else x for x in v]) for k, v in d.items()}
sess = np.array([r["session_id"] for r in R]); us = np.unique(sess)
utt = np.array([r["kind"] == "utt" for r in R])
has = utt & np.array([bool(r["hyp_text"].strip()) for r in R])
nref = np.array([r["n_ref"] for r in R], float)
ofr = np.array([np.nan if r["overlap_frac"] is None else r["overlap_frac"] for r in R], float)


def ci(f, mask):
    """95% CI of f(index array), resampling meetings."""
    g = {s: np.flatnonzero(mask & (sess == s)) for s in us}
    v = [f(np.concatenate([g[s] for s in rng.choice(us, len(us))])) for _ in range(1000)]
    return np.nanquantile(v, [.025, .975])


P(f"# {C} / {S} (chime8)\n\nCIs: 95%, resampling meetings ({len(us)}).\n")
P("## Short replies and context\n")
P("| set | n | d k=0 | d k=1 | d k=3 | k1-k0 [CI] | k3-k0 [CI] |\n|---|---|---|---|---|---|---|")
short = nref <= 3
for nm, mk in [("<=3 words, with hyp", has & short), (">3 words, with hyp", has & ~short),
               ("<=3 words, incl. empty", utt & short), ("all utterances", utt)]:
    i = np.flatnonzero(mk); k0, k1, k3 = (A[f"ctx-k{k}"] for k in (0, 1, 3)); cells = []
    for kk in (k1, k3):
        lo, hi = ci(lambda j: (kk - k0)[j].mean(), mk)
        cells.append(f"{(kk - k0)[i].mean():+.3f} [{lo:+.3f}, {hi:+.3f}]")
    P(f"| {nm} | {len(i)} | {k0[i].mean():.3f} | {k1[i].mean():.3f} | {k3[i].mean():.3f} | " + " | ".join(cells) + " |")

P("\n## Error rate by overlapped fraction of the utterance\n\nUtterance records only, sum(n_ref*d)/sum(n_ref).\n")
bins = [(-1, 0, "0"), (0, .25, "(0,.25]"), (.25, .5, "(.25,.5]"), (.5, .75, "(.5,.75]"), (.75, 1.01, "(.75,1]")]
names = ["wer", "chrf", "bertscore", "semdist-minilm", "semdist-large", "ctx-k3", "nli"]
P("| overlap frac | utts | ref words | empty-hyp words % | " + " | ".join(names) + " |\n|" + "---|" * (4 + len(names)))
for lo, hi, nm in bins:
    i = np.flatnonzero(utt & (ofr > lo) & (ofr <= hi))
    if not len(i): continue
    w = nref[i]
    P(f"| {nm} | {len(i)} | {int(w.sum())} | {100 * w[~has[i]].sum() / w.sum():.1f} | "
      + " | ".join(f"{100 * (w * A[n][i]).sum() / w.sum():.1f}" for n in names) + " |")

P("\n## Normalization: corpus error rate, % relative change from raw\n\n| scorer | raw | lower | chime8 | lower vs raw | chime8 vs raw |\n|---|---|---|---|---|---|")
T = {t: {n: json.load(open(f"{B}{t}/{n}.json"))["corpus"]["error_rate"] for n in d} for t in ("", "_lower", "_chime8")}
for t in T:
    b = json.load(open(f"{B}{t}/baselines.json")); T[t].update({n: b[n]["error_rate"] for n in ("cpWER", "tcpWER")})
for n in ["cpWER", "tcpWER"] + list(d):
    r, l, c = (100 * T[t][n] for t in ("", "_lower", "_chime8"))
    P(f"| {n} | {r:.1f} | {l:.1f} | {c:.1f} | {100 * (l / r - 1):+.1f}% | {100 * (c / r - 1):+.1f}% |")

P("\n## Disagreement candidates\n\n4-30 reference words, hypothesis 0.5-2x as long.\n")
el = np.flatnonzero(has & (nref >= 4) & (nref <= 30) & np.array([.5 <= r["n_hyp"] / max(1, r["n_ref"]) <= 2 for r in R]))
rk = {n: A[n][el].argsort().argsort() / len(el) for n in ("wer", "semdist-minilm", "nli")}
for nm, x in [("WER high, semantic distance low", rk["wer"] - rk["semdist-minilm"]),
              ("WER low, semantic distance high", rk["semdist-minilm"] - rk["wer"]),
              ("Semantic distance low, NLI high", rk["nli"] - rk["semdist-minilm"])]:
    P(f"### {nm}\n")
    for j in np.argsort(-x)[:8]:
        i = el[j]; r = R[i]
        P(f"- {r['session_id']} {r['speaker']} {r['start_time']:.1f}s: WER {A['wer'][i]:.2f}, minilm {A['semdist-minilm'][i]:.2f}, NLI {A['nli'][i]:.2f}\n  - REF: {r['ref_text']}\n  - HYP: {r['hyp_text']}")
    P()
open(f"results/analysis/{C}_{S}.md", "w").write("\n".join(out))
