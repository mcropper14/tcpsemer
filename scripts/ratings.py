"""Human study: build the rating sheet, then evaluate returned sheets (README section 7).

    python3 scripts/ratings.py make --folder results/notsofar1_dev/pyannote_whisper_chime8
    python3 scripts/ratings.py eval --sheets annotations/ratings_*.csv

make writes annotations/rating_sheet.csv (no scores) and annotations/rating_key.csv
(scores; do not give this to raters). Items have a non-empty hypothesis and
WER > 0, 24 per WER bucket.
"""
import argparse
import csv
import glob
import json
import os
import random

import numpy as np

BUCKETS = [("(0,.25)", 0, .25), ("[.25,.5)", .25, .5), ("[.5,.75)", .5, .75),
           ("[.75,1)", .75, 1), ("1", 1, 9)]


def load(folder):
    R = json.load(open(f"{folder}/pairs.json"))["records"]
    d = {}
    for f in sorted(glob.glob(f"{folder}/*.json")):
        n = os.path.basename(f)[:-5]
        if n not in ("pairs", "baselines", "agreement"):
            d[n] = json.load(open(f))["d"]
            assert len(d[n]) == len(R), f
    return R, d


def make(a):
    R, d = load(a.folder)
    rng = random.Random(a.seed)
    picked = []
    for name, lo, hi in BUCKETS:
        pool = [i for i, r in enumerate(R) if r["kind"] == "utt" and r["hyp_text"].strip()
                and d["wer"][i] > 0 and lo <= d["wer"][i] < hi
                and r["n_ref"] <= a.max_words and r["n_hyp"] <= a.max_words]
        assert len(pool) >= a.per, (name, len(pool))
        print(f"WER {name}: {len(pool)} eligible, {a.per} sampled")
        picked += [(i, name) for i in rng.sample(pool, a.per)]
    rng.shuffle(picked)
    assert not os.path.exists(a.sheet), f"{a.sheet} exists"
    os.makedirs(os.path.dirname(a.sheet), exist_ok=True)
    with open(a.sheet, "w", newline="", encoding="utf-8-sig") as f, \
            open(a.key, "w", newline="", encoding="utf-8") as g:
        s, k = csv.writer(f), csv.writer(g)
        s.writerow(["id", "context (oldest first)", "REF", "HYP", "rating (1-5)", "comment"])
        k.writerow(["id", "record", "session_id", "wer_bucket", "n_ref", "overlap_frac"] + list(d))
        for n, (i, b) in enumerate(picked, 1):
            r = R[i]
            s.writerow([n, " | ".join(r["context"]), r["ref_text"], r["hyp_text"], "", ""])
            k.writerow([n, i, r["session_id"], b, r["n_ref"], r["overlap_frac"]]
                       + [round(v[i], 6) for v in d.values()])


def tau_b(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    i, j = np.triu_indices(len(x), 1)
    a, b = np.sign(x[i] - x[j]), np.sign(y[i] - y[j])
    den = np.sqrt((a != 0).sum() * (b != 0).sum())
    return float((a * b).sum() / den) if den else float("nan")


def alpha(M, metric="ordinal"):
    """Krippendorff's alpha; M is raters x items with NaN for missing."""
    vals = sorted({v for v in M[~np.isnan(M)]})
    ix = {v: n for n, v in enumerate(vals)}
    o = np.zeros((len(vals),) * 2)
    for col in M.T:
        c = [ix[v] for v in col if not np.isnan(v)]
        if len(c) < 2:
            continue
        for p in range(len(c)):
            for q in range(len(c)):
                if p != q:
                    o[c[p], c[q]] += 1 / (len(c) - 1)
    n = o.sum(0)
    D = np.zeros_like(o)
    for p in range(len(vals)):
        for q in range(len(vals)):
            lo, hi = min(p, q), max(p, q)
            D[p, q] = ((n[lo:hi + 1].sum() - (n[lo] + n[hi]) / 2) ** 2 if metric == "ordinal"
                       else (vals[p] - vals[q]) ** 2)
    e = np.outer(n, n) - np.diag(n)
    den = (e * D).sum() / (n.sum() - 1)
    return float(1 - (o * D).sum() / den) if den else float("nan")


def evaluate(a):
    key = {r["id"]: r for r in csv.DictReader(open(a.key, encoding="utf-8"))}
    ids = sorted(key, key=int)
    M = []
    for f in a.sheets:
        rows = {r["id"]: r for r in csv.DictReader(open(f, encoding="utf-8-sig"))}
        v = []
        for i in ids:
            t = rows.get(i, {}).get("rating (1-5)", "").strip()
            x = float(t) if t else np.nan
            assert np.isnan(x) or x in (1, 2, 3, 4, 5), (f, i, t)
            v.append(x)
        print(f, "rated", int((~np.isnan(v)).sum()), "of", len(ids))
        M.append(v)
    M = np.array(M)
    print("alpha ordinal %.3f  interval %.3f" % (alpha(M), alpha(M, "interval")))
    ok = (~np.isnan(M)).any(0)
    y = np.nanmean(M[:, ok], 0)
    use = [i for i, k in zip(ids, ok) if k]
    rng = np.random.default_rng(0)
    print("scorer  tau_b(-d, mean rating)  95%% bootstrap over items  n=%d" % len(use))
    cols = list(next(iter(key.values())))[6:]
    for c in cols:
        x = -np.array([float(key[i][c]) for i in use])
        bs = [tau_b(x[j], y[j]) for j in (rng.integers(0, len(x), len(x)) for _ in range(1000))]
        print("%-16s %.3f  [%.3f, %.3f]" % (c, tau_b(x, y), *np.nanquantile(bs, [.025, .975])))


p = argparse.ArgumentParser()
sp = p.add_subparsers(dest="cmd", required=True)
m = sp.add_parser("make"); m.add_argument("--folder", required=True)
m.add_argument("--per", type=int, default=24); m.add_argument("--max-words", type=int, default=40)
m.add_argument("--seed", type=int, default=0)
m.add_argument("--sheet", default="annotations/rating_sheet.csv")
e = sp.add_parser("eval"); e.add_argument("--sheets", nargs="+", required=True)
for q in (m, e): q.add_argument("--key", default="annotations/rating_key.csv")
if __name__ == "__main__":
    a = p.parse_args()
    make(a) if a.cmd == "make" else evaluate(a)
