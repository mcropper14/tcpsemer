"""Rule-based meaning-changing and meaning-preserving edits (Experiment 1).

Each edit function takes a list of words and a ``random.Random`` and returns
the edited word list, or ``None`` if the edit does not apply to that
utterance. Paraphrases cannot be made by rules; they are read from a file
(hand-written or LLM-generated and checked by a person), see
:func:`load_paraphrases`.

Inputs are expected in the normalised style of the references (lower case,
no punctuation), e.g. after the ``chime8`` normaliser.
"""
from __future__ import annotations

import json
import random
from typing import Callable, Dict, List, Optional

from .scorers import word_edit_distance

Words = List[str]

# ---- word lists -----------------------------------------------------------

AUX = ["is", "are", "was", "were", "do", "does", "did", "can", "could",
       "will", "would", "should", "have", "has", "had", "must"]
NEG_CONTRACTED = {"isn't": "is", "aren't": "are", "wasn't": "was",
                  "weren't": "were", "don't": "do", "doesn't": "does",
                  "didn't": "did", "can't": "can", "couldn't": "could",
                  "won't": "will", "wouldn't": "would", "shouldn't": "should",
                  "haven't": "have", "hasn't": "has", "hadn't": "had",
                  "mustn't": "must"}
NUMBERS = ["zero", "one", "two", "three", "four", "five", "six", "seven",
           "eight", "nine", "ten", "eleven", "twelve", "fifteen", "twenty",
           "thirty", "forty", "fifty", "hundred", "thousand", "million"]
# Same-kind substitution groups. Words that are often not names ("mark", "march",
# "may", "april") are left out. People include the NOTSOFAR-1 participant aliases.
ENTITY_GROUPS = [
    ["john", "mary", "david", "sarah", "michael", "lisa", "james", "anna",
     "peter", "emma", "paul", "kate", "tom", "laura", "susan", "bert",
     "ernie", "jerry", "walter", "olivia", "carly", "lilly", "serena",
     "sofia", "sophie"],
    ["london", "paris", "tokyo", "berlin", "rome", "madrid", "chicago"],
    ["poland", "hungary", "france", "germany", "italy", "spain", "japan"],
    ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday",
     "sunday"],
    ["january", "february", "june", "july", "august", "september", "october",
     "november", "december"]]
NAMES = [x for g in ENTITY_GROUPS for x in g]
# Only words that are rarely used in another sense (no right/left, up/down,
# on/off, yes/no, first/last, hot/cold, high/low ...).
ANTONYM_PAIRS = [("before", "after"), ("always", "never"), ("more", "less"),
                 ("good", "bad"), ("agree", "disagree"),
                 ("increase", "decrease"), ("accept", "reject"),
                 ("buy", "sell"), ("big", "small"), ("easy", "difficult"),
                 ("cheap", "expensive"), ("win", "lose"),
                 ("possible", "impossible"),
                 ("better", "worse"), ("best", "worst")]
NOT_ANTONYM_NEXT = {"morning", "afternoon", "evening", "night", "luck", "job"}
ANTONYMS = {**{a: b for a, b in ANTONYM_PAIRS}, **{b: a for a, b in ANTONYM_PAIRS}}
FILLERS = ["uh", "um", "you know"]
FILLERS_DELETABLE = {"uh", "um", "uhm", "umm", "hmm", "er", "erm", "ah"}
CONTRACTIONS = {("do", "not"): "don't", ("does", "not"): "doesn't",
                ("did", "not"): "didn't", ("is", "not"): "isn't",
                ("are", "not"): "aren't", ("was", "not"): "wasn't",
                ("can", "not"): "can't", ("will", "not"): "won't",
                ("i", "am"): "i'm", ("you", "are"): "you're",
                ("we", "are"): "we're", ("they", "are"): "they're",
                ("it", "is"): "it's", ("that", "is"): "that's",
                ("there", "is"): "there's", ("i", "will"): "i'll",
                ("we", "will"): "we'll", ("i", "have"): "i've",
                ("we", "have"): "we've", ("let", "us"): "let's",
                ("i", "would"): "i'd", ("what", "is"): "what's"}
UNCONTRACT = {v: list(k) for k, v in CONTRACTIONS.items()}


# ---- meaning-changing -----------------------------------------------------

PRONOUNS = {"i", "you", "he", "she", "it", "we", "they"}
SUBJECTS = PRONOUNS | {"that", "this", "there", "these", "those"}
NEGATABLE_CONTRACTED = {"i'm", "you're", "we're", "they're", "he's", "she's",
                        "it's", "that's", "there's"}
NOT_AFTER = {"not", "never", "no", "nothing", "n't"} | PRONOUNS


def _participle(x):
    return x == "been" or (len(x) > 4 and x.endswith(("ed", "en")))


def _neg_options(w):
    opts = []
    for i, x in enumerate(w):
        prev = w[i - 1] if i else ""
        nxt = w[i + 1] if i + 1 < len(w) else ""
        if x == "not":
            if prev in AUX or prev in NEGATABLE_CONTRACTED:
                if nxt and nxt not in PRONOUNS:
                    opts.append(("del", i))
        elif x in NEG_CONTRACTED:
            # "don't you" / "isn't it" are questions or tags
            if prev and nxt and nxt not in PRONOUNS:
                opts.append(("del", i))
        elif not nxt or nxt in NOT_AFTER or nxt in FILLERS_DELETABLE:
            continue
        elif x in NEGATABLE_CONTRACTED:
            opts.append(("ins", i))
        elif x in AUX and prev in SUBJECTS:  # rules out inverted questions
            if x in ("do", "does", "did"):
                continue
            if x in ("have", "has", "had") and not _participle(nxt):
                continue
            opts.append(("ins", i))
    return opts


def negation(w: Words, rng: random.Random) -> Optional[Words]:
    """Delete a negation (``not``, ``isn't`` -> ``is``) or insert ``not`` after
    a subject + auxiliary. Questions and positions where the result would be
    ungrammatical are skipped (by simple rules, so check a sample)."""
    opts = _neg_options(w)
    if not opts:
        return None
    op, i = rng.choice(opts)
    if op == "del":
        return w[:i] + w[i + 1:] if w[i] == "not" else w[:i] + [NEG_CONTRACTED[w[i]]] + w[i + 1:]
    return w[:i + 1] + ["not"] + w[i + 1:]


def _substitute(w, rng, vocab, choices):
    idx = [i for i, x in enumerate(w) if x in vocab]
    if not idx:
        return None
    i = rng.choice(idx)
    return w[:i] + [rng.choice([c for c in choices(w[i]) if c != w[i]])] + w[i + 1:]


NUMBER_GROUPS = [[x for x in NUMBERS if x not in ("one", "hundred", "thousand", "million")],
                 ["hundred", "thousand", "million"]]


def number(w, rng):
    """Change a digit string or number word ("one" is skipped: often a pronoun)."""
    digit = [i for i, x in enumerate(w) if x.isdigit()]
    words = [x for g in NUMBER_GROUPS for x in g]
    if digit and (rng.random() < 0.5 or not any(x in words for x in w)):
        i = rng.choice(digit)
        new = str(int(w[i]) + rng.choice([-2, -1, 1, 2, 10]))
        new = new if new != w[i] and not new.startswith("-") else str(int(w[i]) + 1)
        return w[:i] + [new] + w[i + 1:]
    return _substitute(w, rng, set(words),
                       lambda x: next(g for g in NUMBER_GROUPS if x in g))


def entity(w, rng):
    return _substitute(w, rng, set(NAMES),
                       lambda x: next(g for g in ENTITY_GROUPS if x in g))


def antonym(w, rng):
    # a word said twice is skipped: changing one copy gives "bad idea good idea"
    idx = [i for i, x in enumerate(w) if x in ANTONYMS and w.count(x) == 1
           and not (i + 1 < len(w) and w[i + 1] in NOT_ANTONYM_NEXT)
           and not (i and x == "more" and w[i - 1] in ("any", "no"))
           and not (i and w[i - 1] in ("before", "after"))]
    if not idx:
        return None
    i = rng.choice(idx)
    return w[:i] + [ANTONYMS[w[i]]] + w[i + 1:]


STOP = set("""a an the and or but so because if then of to in on at for with from by
as that this these those it its i you he she we they me him her us them my your
his our their is are was were be been being do does did have has had can could
will would should must may might not no yes yeah yep ok okay oh uh um mm-hmm hmm
ah well right like just really very know mean think i'm it's that's you're we're
they're there there's here what which who how when where why also too all some
any up down out off about kind sort gonna wanna gotta""".split())


def content_drop(w, rng, size):
    """Delete ``size`` consecutive words, at least two thirds of them content
    words that do not occur elsewhere, so the information is really lost."""
    if len(w) < size + 2:
        return None
    starts = [i for i in range(len(w) - size + 1)
              if sum(x not in STOP and w.count(x) == 1
                     for x in w[i:i + size]) * 3 >= 2 * size]
    if not starts:
        return None
    i = rng.choice(starts)
    return w[:i] + w[i + size:]


def multi(w, rng):
    """Two different single-word meaning-changing edits. Negation and antonym
    are never combined: "not a bad idea" would undo itself."""
    fs = [rng.choice([negation, antonym]), number, entity]
    rng.shuffle(fs)
    out, n = list(w), 0
    for f in fs:
        new = f(list(out), rng)
        if new is not None and new != out:
            out, n = new, n + 1
        if n == 2:
            return out
    return None


# ---- meaning-preserving ---------------------------------------------------

def filler(w, rng):
    """Delete an existing filler if there is one, else insert one."""
    dels = [i for i, x in enumerate(w) if x in FILLERS_DELETABLE]
    if dels and rng.random() < 0.5:
        i = rng.choice(dels)
        return w[:i] + w[i + 1:]
    i = rng.randrange(1, len(w)) if len(w) > 1 else 1
    return w[:i] + rng.choice(FILLERS).split() + w[i:]


def contraction(w, rng):
    opts = [("c", i) for i in range(len(w) - 1) if (w[i], w[i + 1]) in CONTRACTIONS]
    opts += [("u", i) for i, x in enumerate(w) if x in UNCONTRACT]
    if not opts:
        return None
    op, i = rng.choice(opts)
    if op == "c":
        return w[:i] + [CONTRACTIONS[(w[i], w[i + 1])]] + w[i + 2:]
    return w[:i] + UNCONTRACT[w[i]] + w[i + 1:]


def repetition(w, rng):
    """Repeat a word or a two-word span (a stutter / restart)."""
    i = rng.randrange(len(w))
    n = 2 if i + 1 < len(w) and rng.random() < 0.3 else 1
    return w[:i + n] + w[i:i + n] + w[i + n:]


CHANGING: Dict[str, Callable] = {"negation": negation, "number": number,
                                 "entity": entity, "antonym": antonym,
                                 "multi": multi}
DROP_SIZES = (2, 3, 4, 5, 7, 9)
PRESERVING: Dict[str, Callable] = {"filler": filler, "contraction": contraction,
                                   "repetition": repetition}


def load_paraphrases(path: str, include_unchecked: bool = False) -> Dict[str, str]:
    """JSON lines with ``{"ref": ..., "paraphrase": ...}`` -> dict.

    Rows that carry an ``ok`` field are used only when it is ``true`` (a person
    checked them), unless ``include_unchecked``; ``ok: false`` is never used.
    """
    out = {}
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            ok = d.get("ok", True)
            if ok is True or (ok is None and include_unchecked):
                out[d["ref"]] = d["paraphrase"]
    return out


def _stratum(r):
    """Exact edit count up to 3, then ranges, crossed with reference length:
    keeps WER close to chance while allowing multi-word rewordings."""
    e, n = r["n_edit"], len(r["ref"].split())
    return (e if e <= 3 else 4 if e <= 5 else 6 if e <= 8 else 9,
            0 if n < 10 else 1 if n < 20 else 2)


def make_perturbations(utterances: List[Dict], n: int = 500, min_words: int = 5,
                       seed: int = 0, balance: bool = True,
                       paraphrases: Optional[Dict[str, str]] = None) -> List[Dict]:
    """Build the perturbed set.

    ``utterances``: dicts with at least ``ref_text`` (and optionally
    ``context``, ``session_id``, ``speaker``, ``start_time``). ``n`` source
    utterances with at least ``min_words`` words are sampled, every
    applicable edit is applied to each, and, if ``balance``, the two classes
    are subsampled so that every (edit count, reference length) stratum has the
    same number of items in both classes (so WER alone can hardly separate
    them). Sources with a paraphrase are always included.
    """
    rng = random.Random(seed)
    pool = [u for u in utterances if len(u["ref_text"].split()) >= min_words]
    seen, uniq = set(), []
    for u in pool:
        if u["ref_text"] not in seen:
            seen.add(u["ref_text"])
            uniq.append(u)
    para = paraphrases or {}
    src = [u for u in uniq if u["ref_text"] in para]
    rest = [u for u in uniq if u["ref_text"] not in para]
    src += rng.sample(rest, min(max(0, n - len(src)), len(rest)))

    items = []
    for si, u in enumerate(src):
        w = u["ref_text"].split()
        edits = [(1, k, f) for k, f in CHANGING.items()] + \
                [(0, k, f) for k, f in PRESERVING.items()]
        for label, kind, f in edits:
            out = f(list(w), rng)
            if out is None or out == w:
                continue
            items.append((si, label, kind, " ".join(out)))
        for size in DROP_SIZES:
            out = content_drop(list(w), rng, size)
            if out is not None:
                items.append((si, 1, "content_drop", " ".join(out)))
        if u["ref_text"] in para:
            items.append((si, 0, "paraphrase", para[u["ref_text"]]))

    rows = []
    for si, label, kind, hyp in items:
        u = src[si]
        ref = u["ref_text"]
        rows.append({"src": si, "ref": ref, "hyp": hyp,
                     "label": label,  # 1 = meaning-changing
                     "class": "changing" if label else "preserving",
                     "edit": kind,
                     "n_edit": word_edit_distance(ref.split(), hyp.split()),
                     "context": u.get("context", []),
                     "session_id": u.get("session_id"),
                     "speaker": u.get("speaker"),
                     "start_time": u.get("start_time")})

    if balance:
        by = {}
        for r in rows:
            by.setdefault((_stratum(r), r["label"]), []).append(r)
        kept = []
        for e in sorted({k[0] for k in by}):
            a, b = by.get((e, 0), []), by.get((e, 1), [])
            m = min(len(a), len(b))
            kept += rng.sample(a, m) + rng.sample(b, m)
        rows = sorted(kept, key=lambda r: (r["src"], r["label"], r["edit"]))
    for i, r in enumerate(rows):
        r["id"] = i
    return rows
