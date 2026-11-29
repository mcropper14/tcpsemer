"""Rescore after deleting extra hypothesis words found in another speaker's nearby reference.

    python scripts/noleak.py make                  # pairs for three variants (no models)
    python scripts/noleak.py score SCORER...       # resumable, skips finished files
    python3 scripts/noleak.py report

Oracle analysis (uses the references). Variants of the _lower NOTSOFAR-1 pairs:
base: unchanged; noleak: words in matched extra bigrams removed; control: the same
number of extra-run words removed per utterance, chosen at random from words NOT in a
matched bigram (fewer if not enough exist). Same utterances and N_ref throughout.
"""
import difflib, json, os, random, re, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
O = "results/analysis/noleak"; F = "results/notsofar1_dev/pyannote_whisper_lower"


def make():
    P = json.load(open(F + "/pairs.json")); nrm = lambda t: re.sub(r"[.?!,]", "", t.lower()).split()
    seg = {}
    for s in json.load(open("data/notsofar1_dev/ref.json")):
        seg.setdefault(s["session_id"], []).append((float(s["start_time"]), float(s["end_time"]), str(s["speaker"]), nrm(s["words"])))
    rng = random.Random(0); n = {"leak": 0, "control": 0, "utts": 0, "emptied": 0}
    V = {"noleak": json.loads(json.dumps(P)), "control": json.loads(json.dumps(P))}
    for i, r in enumerate(P["records"]):
        if r["kind"] != "utt" or not r["hyp_text"].strip(): continue
        rf, hy = r["ref_text"].split(), r["hyp_text"].split(); near = set()
        for st, et, sp, w in seg[r["session_id"]]:
            if sp != str(r["speaker"]) and st < r["end_time"] + 2 and et > r["start_time"] - 2: near |= set(zip(w, w[1:]))
        leak, ext = set(), set()
        for tag, _, _, b1, b2 in difflib.SequenceMatcher(None, rf, hy, autojunk=False).get_opcodes():
            if tag in ("insert", "replace"):
                ext |= set(range(b1, b2))
                for j in range(b1, b2 - 1):
                    if (hy[j], hy[j + 1]) in near: leak |= {j, j + 1}
        if not leak: continue
        other = sorted(ext - leak); ctl = set(rng.sample(other, min(len(leak), len(other))))
        n["leak"] += len(leak); n["control"] += len(ctl); n["utts"] += 1; n["emptied"] += len(leak) == len(hy)
        for v, dele in (("noleak", leak), ("control", ctl)):
            t = [w for j, w in enumerate(hy) if j not in dele]
            V[v]["records"][i].update(hyp_text=" ".join(t), n_hyp=len(t))
    for v in V:
        os.makedirs(f"{O}/{v}", exist_ok=True); json.dump(V[v], open(f"{O}/{v}/pairs.json", "w"))
    json.dump(n, open(f"{O}/counts.json", "w")); print(n)


def score(names):
    from semscore.aggregate import run_scorer
    from semscore.scorers import get_scorer
    for v in ("noleak", "control"):
        P = json.load(open(f"{O}/{v}/pairs.json"))
        for s in names:
            f = f"{O}/{v}/{s}.json"
            if os.path.exists(f): continue
            res = run_scorer(P, get_scorer(s)); json.dump(res, open(f + ".part", "w")); os.rename(f + ".part", f)
            print(v, s, f"{res['corpus']['error_rate']:.4f}", flush=True)
    print("ALL DONE")


def report():
    print(json.load(open(O + "/counts.json")))
    print("| scorer | base | noleak | control |\n|---|---|---|---|")
    for f in sorted(os.listdir(O + "/noleak")):
        if f == "pairs.json" or not f.endswith(".json") or not os.path.exists(f"{O}/control/{f}"): continue
        b, a, c = (100 * json.load(open(p + "/" + f))["corpus"]["error_rate"] for p in (F, O + "/noleak", O + "/control"))
        print(f"| {f[:-5]} | {b:.1f} | {a:.1f} ({a-b:+.1f}) | {c:.1f} ({c-b:+.1f}) |")


{"make": make, "score": lambda: score(sys.argv[2:]), "report": report}[sys.argv[1]]()
