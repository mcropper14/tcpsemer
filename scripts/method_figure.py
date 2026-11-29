"""Method overview -> paper/figs/fig_method.pdf (and .png in results/analysis)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({"font.size": 7, "pdf.fonttype": 42})
INK, MUT, BLUE, ORG = "#0b0b0b", "#52514e", "#2a78d6", "#eb6834"
f, ax = plt.subplots(figsize=(3.4, 3.55)); ax.set_xlim(0, 100); ax.set_ylim(0, 104); ax.axis("off")
f.subplots_adjust(0, 0, 1, 1)
def box(x, y, w, h, t, ec=MUT, fc="white", b=False, s=7):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.5", ec=ec, fc=fc, lw=1))
    ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", color=INK, fontsize=s, fontweight="bold" if b else "normal", linespacing=1.25)
def arr(x1, y1, x2, y2):
    ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="-|>", color=MUT, lw=1, shrinkA=0, shrinkB=0, mutation_scale=7))
box(4, 92, 42, 10, "Reference\nspeaker, time, words"); box(54, 92, 42, 10, "System output\nspeaker, time, words")
arr(25, 92, 25, 86); arr(75, 92, 75, 86)
box(4, 66, 92, 20, "", BLUE, "#eaf2fc")
ax.text(50, 82.5, "Fixed: tcpSemER alignment", ha="center", va="center", fontsize=7.5, fontweight="bold", color=INK)
ax.text(50, 73.5, "speaker assignment (min. tcpWER, 5 s collar)\ntime-constrained word alignment\nsplit into utterances at gaps > 2 s", ha="center", va="center", color=INK, linespacing=1.3)
arr(50, 66, 50, 60)
box(4, 50, 92, 10, "Aligned pairs $(R, H)$, $H$ may be empty,\nwith $k$ preceding reference turns as context $C$")
arr(50, 50, 50, 44)
box(4, 19, 92, 25, "", ORG, "#fdf0ea")
ax.text(50, 40.5, "Varied: dissimilarity $d_f(R, H)$", ha="center", va="center", fontsize=7.5, fontweight="bold", color=INK)
for i, t in enumerate(["Edit\nWER", "N-gram\nchrF, BLEU", "Sentence\nembedding"]): box(7 + i * 29.5, 29.2, 27, 8.2, t, MUT, "white", s=6.5)
for i, t in enumerate(["Token\nBERTScore", "Context\n$k$ = 0, 1, 3", "NLI, both\ndirections"]): box(7 + i * 29.5, 20.2, 27, 8.2, t, MUT, "white", s=6.5)
arr(50, 19, 50, 13)
box(4, 1, 92, 12, "Error $= \\left(\\sum |R|\\, d_f + N_{ins} + N_{miss} + N_{spk}\\right) / N_{ref}$\nempty $H$: $d_f = 1$")
f.savefig("paper/figs/fig_method.pdf"); f.savefig("results/analysis/fig_method.png", dpi=200)
