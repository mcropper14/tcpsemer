"""Ablation tables -> results/ablation/report.md (run from anywhere in the repo root; CPU only, no models)."""
import glob, json, os
import numpy as np
from perturb_matched import strat, ed, ne
from perturb_report import X, y, ids, boots, auc
X = dict(X); Z = {}
for f in sorted(glob.glob("results/ablation/perturb/*.json")):
    r = json.load(open(f)); assert r["ids"] == ids; Z[os.path.basename(f)[:-5]] = np.array(r["d"])
X.update(Z)
for n in ("semdist-large", "semdist-mpnet", "chrf"): X["nli+" + n] = (X["nli"] + X[n]) / 2
L = ["# Scorer ablations", "", "| scorer | AUC all | size-matched | minus nli (all, paired) |", "|---|---|---|---|"]
q = lambda v: "[%.3f, %.3f]" % tuple(np.quantile(v, [.025, .975]))
A = {n: np.array([auc(X[n][b], y[b]) for b in boots]) for n in X}
for n in sorted(X, key=lambda n: -auc(X[n], y)):
    L.append(f"| {n} | {auc(X[n], y):.3f} {q(A[n])} | {strat(X[n], y, ne):.3f} | {auc(X[n], y)-auc(X['nli'], y):+.3f} {q(A[n]-A['nli'])} |")
F = "results/notsofar1_dev/pyannote_whisper_chime8/"
L += ["", "# NOTSOFAR-1, System 1, CHiME-8: word-weighted vs unweighted (%)", "", "| scorer | error rate | mean_d (deletions count 1) | mean d, non-empty hyp only, word-weighted | same, unweighted |", "|---|---|---|---|---|"]
recs = json.load(open(F + "pairs.json"))["records"]
m = np.array([r["kind"] == "utt" and bool(r["hyp_text"].strip()) for r in recs]); w = np.array([r["n_ref"] for r in recs], float)
for f in sorted(glob.glob(F + "*.json")) + sorted(glob.glob("results/ablation/notsofar1_dev/*.json")):
    n = os.path.basename(f)[:-5]
    if n in ("pairs", "baselines", "agreement"): continue
    r = json.load(open(f)); d = np.array([np.nan if v is None else v for v in r["d"]], float)
    L.append(f"| {n} | {100*r['corpus']['error_rate']:.1f} | {100*r['corpus']['mean_d']:.1f} | {100*(d[m]*w[m]).sum()/w[m].sum():.1f} | {100*d[m].mean():.1f} |")
os.makedirs("results/ablation", exist_ok=True); open("results/ablation/report.md", "w").write("\n".join(L) + "\n"); print("\n".join(L))
