"""Perturbation AUC tables with CIs -> results/analysis/perturbation.md/.json

CIs resample source utterances (1000x). Robustness sets drop rows the LLM judge
marked mislabeled / ungrammatical; only its 430-row sample was judged.
"""
import csv, json
import numpy as np
D = "results/perturb_v2"
rows = [json.loads(l) for l in open(f"{D}/perturbed.jsonl")]
ds = [json.loads(l) for l in open(f"{D}/d.jsonl")]
assert [r["id"] for r in rows] == [x["id"] for x in ds]
judge = {int(r["id"]): r for r in csv.DictReader(open(f"{D}/spot_check_llm_judge.csv"))}
names = [k for k in ds[0] if k not in ("id", "edit", "label")]
X = {n: np.array([x[n] for x in ds]) for n in names}
y = np.array([r["label"] for r in rows]); ed = np.array([r["edit"] for r in rows])
src = np.array([r["src"] for r in rows]); ids = [r["id"] for r in rows]
us, inv = np.unique(src, return_inverse=True)
mem = [np.flatnonzero(inv == g) for g in range(len(us))]

def auc(s, l):
    p, n = s[l == 1], s[l == 0]
    if not len(p) or not len(n): return np.nan
    v, c = np.unique(n, return_counts=True); cum = np.concatenate([[0], np.cumsum(c)])
    lo = np.searchsorted(v, p, "left"); hi = np.searchsorted(v, p, "right")
    return float((cum[lo] + cum[hi]).sum() / 2 / (len(p) * len(n)))

rng = np.random.default_rng(0)
boots = [np.concatenate([mem[g] for g in rng.integers(0, len(us), len(us))]) for _ in range(1000)]
def ci(f): return np.nanquantile([f(b) for b in boots], [.025, .975]).tolist()

bad = np.array([i in judge and judge[i]["label_correct(y/n)"] == "n" for i in ids])
ung = np.array([i in judge and judge[i]["grammatical(y/n)"] == "n" for i in ids])
jud = np.array([i in judge for i in ids])
sets = {"all": np.ones(len(y), bool), "no content_drop": ed != "content_drop",
        "all minus judged-mislabeled": ~bad, "no content_drop, minus mislabeled": (ed != "content_drop") & ~bad,
        "judged rows only, as labeled": jud, "judged rows only, mislabeled + ungrammatical removed": jud & ~bad & ~ung}
res = {"sets": {}, "by_edit": {}, "n": {}}
L = ["# Perturbation AUC", ""]
L += ["| scorer | " + " | ".join(sets) + " |", "|---|" + "---|" * len(sets)]
L += ["| n changing / preserving | " + " | ".join(f"{int((m & (y == 1)).sum())} / {int((m & (y == 0)).sum())}" for m in sets.values()) + " |"]
for n in names:
    c = []
    for k, m in sets.items():
        a = auc(X[n][m], y[m]); lo, hi = ci(lambda b: auc(X[n][b][m[b]], y[b][m[b]]))
        res["sets"].setdefault(k, {})[n] = [a, lo, hi]; c.append(f"{a:.3f} [{lo:.3f}, {hi:.3f}]")
    L.append(f"| {n} | " + " | ".join(c) + " |")
E = ["negation", "antonym", "number", "entity", "multi", "content_drop"]
L += ["", "## Each changing edit type against all preserving items", "", "| scorer | " + " | ".join(f"{e} (n={int((ed == e).sum())})" for e in E) + " |", "|---|" + "---|" * len(E)]
for n in names:
    c = []
    for e in E:
        m = (ed == e) | (y == 0); a = auc(X[n][m], y[m]); lo, hi = ci(lambda b: auc(X[n][b][m[b]], y[b][m[b]]))
        res["by_edit"].setdefault(e, {})[n] = [a, lo, hi]; c.append(f"{a:.3f} [{lo:.3f}, {hi:.3f}]")
    L.append(f"| {n} | " + " | ".join(c) + " |")
L += ["", "## Mean d by preserving edit", "", "| scorer | filler | repetition | contraction | paraphrase |", "|---|---|---|---|---|"]
for n in names: L.append(f"| {n} | " + " | ".join(f"{X[n][ed == e].mean():.3f}" for e in ("filler", "repetition", "contraction", "paraphrase")) + " |")
L += ["", "## Paired AUC differences", ""]
for a, b in [("nli", "semdist-large"), ("semdist-large", "semdist-mpnet"), ("semdist-minilm", "chrf"), ("ctx-k3", "ctx-k0")]:
    for k in ("all", "no content_drop"):
        m = sets[k]; f = lambda i: auc(X[a][i][m[i]], y[i][m[i]]) - auc(X[b][i][m[i]], y[i][m[i]])
        lo, hi = ci(f); L.append(f"- {a} - {b}, {k}: {f(np.arange(len(y))):+.3f} [{lo:+.3f}, {hi:+.3f}]")
        res.setdefault("diff", {})[f"{a}-{b}|{k}"] = [f(np.arange(len(y))), lo, hi]
open("results/analysis/perturbation.md", "w").write("\n".join(L)); json.dump(res, open("results/analysis/perturbation.json", "w"), indent=1)
