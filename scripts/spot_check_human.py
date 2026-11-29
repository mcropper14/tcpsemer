"""Blind human spot check of perturbation labels.

    python3 scripts/spot_check_human.py make
    python3 scripts/spot_check_human.py eval annotations/spotcheck_NAME.csv ...

The sheet mixes random content_drop and negation rows with preserving rows so the
class can't be guessed; edit type and judge labels are only in the key.
"""
import csv, json, os, random, sys
import itertools
SHEET, KEY = "annotations/spotcheck_sheet.csv", "annotations/spotcheck_key.csv"
Q1, Q2 = "meaning changed? (y/n)", "HYP grammatical for speech? (y/n)"
if sys.argv[1] == "make":
    assert not os.path.exists(SHEET)
    r = list(csv.DictReader(open("results/perturb_v2/spot_check_llm_judge.csv", encoding="utf-8")))
    rng = random.Random(0); pick = []
    for e, n in (("content_drop", 25), ("negation", 25)): pick += rng.sample([x for x in r if x["edit"] == e], n)
    pick += rng.sample([x for x in r if x["assigned_class"] == "preserving"], 20)
    rng.shuffle(pick)
    with open(SHEET, "w", newline="", encoding="utf-8-sig") as f, open(KEY, "w", newline="", encoding="utf-8") as g:
        s, k = csv.writer(f), csv.writer(g)
        s.writerow(["n", "REF", "HYP", Q1, Q2, "comment"])
        k.writerow(["n", "id", "edit", "assigned_class", "judge_label_correct", "judge_grammatical"])
        for i, x in enumerate(pick, 1):
            s.writerow([i, x["ref"], x["hyp"], "", "", ""])
            k.writerow([i, x["id"], x["edit"], x["assigned_class"], x["label_correct(y/n)"], x["grammatical(y/n)"]])
    print(len(pick), "rows")
else:
    key = {x["n"]: x for x in csv.DictReader(open(KEY, encoding="utf-8"))}
    H = {}
    for f in sys.argv[2:]:
        H[f] = {}
        for x in csv.DictReader(open(f, encoding="utf-8-sig")):
            a, g = x[Q1].strip().lower()[:1], x[Q2].strip().lower()[:1]
            assert a in ("y", "n", "") and g in ("y", "n", ""), (f, x["n"])
            H[f][x["n"]] = (a, g)
    print("per rater and edit: label error = human disagrees with the assigned class")
    for f, h in H.items():
        for e in sorted({k["edit"] for k in key.values()}):
            m = [n for n, k in key.items() if k["edit"] == e and h.get(n, ("", ""))[0]]
            if not m: continue
            err = [(h[n][0] == "y") != (key[n]["assigned_class"] == "changing") for n in m]
            jw = [key[n]["judge_label_correct"] == "n" for n in m]
            gr = [n for n in m if h[n][1]]
            print(f"{f} {e:12s} n={len(m)} human label error {sum(err)}, judge label error {sum(jw)}, agree {sum(a == b for a, b in zip(err, jw))}/{len(m)}; "
                  f"ungrammatical human {sum(h[n][1] == 'n' for n in gr)}, judge {sum(key[n]['judge_grammatical'] == 'n' for n in gr)}")
    for a, b in itertools.combinations(H, 2):
        m = [n for n in key if H[a].get(n, ("",))[0] and H[b].get(n, ("",))[0]]
        if m: print(f"{a} vs {b}: meaning agreement {sum(H[a][n][0] == H[b][n][0] for n in m)}/{len(m)}")
