"""Edit-size-matched perturbation AUC -> results/analysis/perturbation_matched.md

Stratified AUC: changing vs preserving pairs are compared only within the same
number of edited words; strata are pooled by pair count. CIs resample source utterances.
"""
import json
import numpy as np
from perturb_report import X, y, ed, rows, boots, names, auc
ne = np.array([r["n_edit"] for r in rows])
def strat(s, l, k):
    num = den = 0
    for v in np.unique(k):
        m = k == v; p, n = (l[m] == 1).sum(), (l[m] == 0).sum()
        if p and n: num += auc(s[m], l[m]) * p * n; den += p * n
    return num / den if den else np.nan
cd, par = ed == "content_drop", ed == "paraphrase"
S = {"all, same size": np.ones(len(y), bool), "no content_drop, same size": ~cd,
     "no content_drop/paraphrase, same size": ~cd & ~par, "1 edited word only": ne == 1, "2 edited words only": ne == 2}
L = ["# Edit-size-matched AUC", "", "Counts by edited words (changing / preserving):", ""]
for v in np.unique(ne): L.append(f"- {v}: {((ne==v)&(y==1)).sum()} / {((ne==v)&(y==0)).sum()} (without content_drop {((ne==v)&(y==1)&~cd).sum()})")
L += ["", "| scorer | " + " | ".join(S) + " |", "|---|" + "---|" * len(S)]
out = {}
for n in names:
    c = []
    for k, m in S.items():
        a = strat(X[n][m], y[m], ne[m])
        lo, hi = np.nanquantile([strat(X[n][b][m[b]], y[b][m[b]], ne[b][m[b]]) for b in boots[:500]], [.025, .975])
        out.setdefault(k, {})[n] = [a, lo, hi]; c.append(f"{a:.3f} [{lo:.3f}, {hi:.3f}]")
    L.append(f"| {n} | " + " | ".join(c) + " |")
open("results/analysis/perturbation_matched.md", "w").write("\n".join(L)); json.dump(out, open("results/analysis/perturbation_matched.json", "w"), indent=1)
