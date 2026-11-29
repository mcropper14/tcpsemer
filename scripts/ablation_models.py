"""Extra encoders and scorer ablations (REGISTRY is left unchanged).

    python scripts/ablation_models.py      # resumable; writes results/ablation/{perturb,notsofar1_dev}/NAME.json
"""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from semscore.aggregate import run_scorer
from semscore.scorers import BERTScoreScorer, NLIScorer, Scorer, SemDistScorer

O = "results/ablation"


class Dir(Scorer):
    """NLI with one model shared by every way of combining the two directions."""
    def __init__(self, base, how, name):
        self.base, self.how, self.name = base, how, name

    def dissim_batch(self, refs, hyps, ctxs=None):
        if not refs:
            return []
        f, b = self.base._p_entail(refs, hyps), self.base._p_entail(hyps, refs)
        c = {"fwd": lambda x, y: x, "bwd": lambda x, y: y, "min": min, "mean": lambda x, y: (x + y) / 2}[self.how]
        return [1 - c(x, y) for x, y in zip(f, b)]

    def config(self):
        return {"name": self.name, "model": self.base.model_name, "how": self.how}


S = [SemDistScorer("BAAI/bge-small-en-v1.5", name="bge-small"), SemDistScorer("BAAI/bge-base-en-v1.5", name="bge-base"),
     SemDistScorer("thenlper/gte-large", name="gte-large"), BERTScoreScorer(rescale=False, name="bertscore-norescale")]
for m, t in (("microsoft/deberta-large-mnli", "deberta"), ("FacebookAI/roberta-large-mnli", "roberta")):
    b = NLIScorer(m)
    S += [Dir(b, h, f"nli-{t}-{h}") for h in ("min", "mean", "fwd", "bwd")]
rows = [json.loads(l) for l in open("results/perturb_v2/perturbed.jsonl")]
P = json.load(open("results/notsofar1_dev/pyannote_whisper_chime8/pairs.json"))


def save(f, x):
    os.makedirs(os.path.dirname(f), exist_ok=True); p = f"{f}.{os.getpid()}.part"; json.dump(x, open(p, "w")); os.replace(p, f)


if sys.argv[1:]:
    S = [s for s in S if s.name in sys.argv[1:]]; assert len(S) == len(sys.argv) - 1
for s in S:
    f = f"{O}/perturb/{s.name}.json"
    if not os.path.exists(f):
        save(f, {"ids": [r["id"] for r in rows], "d": s.dissim_batch([r["ref"] for r in rows], [r["hyp"] for r in rows]), "config": s.config()})
    f = f"{O}/notsofar1_dev/{s.name}.json"
    if not os.path.exists(f):
        r = run_scorer(P, s); save(f, r); print(s.name, f"{r['corpus']['error_rate']:.4f}", flush=True)
print("ALL DONE")
