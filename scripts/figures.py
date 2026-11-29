"""Paper figures -> results/analysis/fig_*.{pdf,png}. Reads results/analysis/perturbation.json and NOTSOFAR-1 scores."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from ratings import load
INK, MUT, GRID, C = "#0b0b0b", "#52514e", "#e4e3df", ["#2a78d6", "#eb6834", "#1baf7a"]
plt.rcParams.update({"font.size": 8, "axes.edgecolor": MUT, "axes.labelcolor": INK, "xtick.color": MUT, "ytick.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
O = "results/analysis/fig_"
NM = {"wer": "WER", "chrf": "chrF", "bleu": "BLEU", "semdist-minilm": "MiniLM", "semdist-mpnet": "mpnet",
      "semdist-large": "bge-large", "bertscore": "BERTScore", "ctx-k0": "ctx k=0", "ctx-k1": "ctx k=1", "ctx-k3": "ctx k=3", "nli": "NLI"}
def save(f, n):
    f.tight_layout()
    for e in ("pdf", "png"): f.savefig(O + n + "." + e, dpi=200)
    plt.close(f)

p = json.load(open("results/analysis/perturbation.json"))["sets"]
order = sorted(NM, key=lambda n: p["all"][n][0])
f, ax = plt.subplots(figsize=(3.4, 3.1)); yy = np.arange(len(order))
for k, (s, lab, mk) in enumerate([("all", "All edits", "o"), ("no content_drop", "Without content drop", "s")]):
    v = np.array([p[s][n] for n in order]); o = yy + (.17 if k == 0 else -.17)
    ax.hlines(o, v[:, 1], v[:, 2], color=C[k], lw=2); ax.plot(v[:, 0], o, mk, color=C[k], ms=5, mec="white", mew=.8, label=lab)
ax.axvline(.5, color=MUT, lw=.8, ls=":"); ax.set_yticks(yy, [NM[n] for n in order]); ax.set_xlim(.3, 1.0); ax.set_xlabel("AUC (95% CI)")
ax.grid(axis="x", color=GRID, lw=.6); ax.set_axisbelow(True)
ax.legend(loc="lower center", bbox_to_anchor=(.45, 1.0), ncol=2, frameon=False, fontsize=7); save(f, "perturbation_auc")

R, d = load("results/notsofar1_dev/pyannote_whisper_chime8")
bins = [(-1, 0, "0"), (0, .25, "0–25"), (.25, .5, "25–50"), (.5, .75, "50–75"), (.75, 1.01, "75–100")]
w = np.array([r["n_ref"] for r in R], float); ov = np.array([np.nan if r["overlap_frac"] is None else r["overlap_frac"] for r in R], float)
u = np.array([r["kind"] == "utt" for r in R]); hy = np.array([bool(r["hyp_text"].strip()) for r in R])
f, axs = plt.subplots(1, 2, figsize=(6.8, 2.6), sharey=True)
for ax, sel, t in [(axs[0], u, "All utterances"), (axs[1], u & hy, "Non-empty hypothesis only")]:
    for n, c in zip(["nli", "wer", "semdist-large"], C):
        X = np.array([0 if x is None else x for x in d[n]]); ys = []
        for lo, hi, _ in bins:
            m = sel & (ov > lo) & (ov <= hi); ys.append(100 * (w * X)[m].sum() / w[m].sum())
        ax.plot(range(5), ys, "-o", color=c, lw=2, ms=5, mec="white", mew=.8, label=NM[n]); ax.text(4.15, ys[-1], NM[n], va="center", color=INK, fontsize=7)
    ax.set_xticks(range(5), [b[2] for b in bins]); ax.set_xlim(-.2, 5.0); ax.set_ylim(0, 100); ax.set_xlabel("Overlapped share of utterance (%)"); ax.set_title(t, fontsize=8, color=INK); ax.grid(axis="y", color=GRID, lw=.6)
axs[0].set_ylabel("Error rate (%)"); axs[0].legend(frameon=False, fontsize=7, loc="upper left"); save(f, "overlap")

B = "results/notsofar1_dev/pyannote_whisper"
T = {t: {n: json.load(open(f"{B}{t}/{n}.json"))["corpus"]["error_rate"] for n in NM} for t in ("", "_lower", "_chime8")}
ch = {n: [100 * (T[t][n] / T[""][n] - 1) for t in ("_lower", "_chime8")] for n in NM}
o2 = sorted(NM, key=lambda n: -ch[n][1]); f, ax = plt.subplots(figsize=(3.4, 3.1))
for k, lab in enumerate(["lower", "chime8"]):
    ax.barh(yy + (.19 if k == 0 else -.19), [ch[n][k] for n in o2], .34, color=C[k], label=lab)
ax.axvline(0, color=MUT, lw=.8); ax.set_yticks(yy, [NM[n] for n in o2]); ax.set_xlabel("Change in error rate vs. raw text (%)"); ax.grid(axis="x", color=GRID, lw=.6); ax.set_axisbelow(True)
ax.legend(loc="lower center", bbox_to_anchor=(.45, 1.0), ncol=2, frameon=False, fontsize=7); save(f, "normalization")
