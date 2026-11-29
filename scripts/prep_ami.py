"""AMI manual annotations -> data/ami/ref.json (SegLST).

Downloads ami_public_manual_1.6.2.zip (23 MB, CC BY 4.0) and converts the
NXT words/segments layers. One SegLST utterance per AMI segment; its text is
the segment's <w> tokens with punctuation attached to the preceding word.
Vocal sounds, gaps and disfluency markers are dropped.

Splits follow the standard "full-corpus ASR" partition (Kaldi/lhotse):

    python scripts/prep_ami.py                 # eval (default)
    python scripts/prep_ami.py --split dev --out data/ami_dev

speaker is the per-meeting channel letter (A-E), session_id the meeting id.
"""
import argparse
import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

from _prep_common import fetch, write_outputs

URL = "https://groups.inf.ed.ac.uk/ami/AMICorpusAnnotations/ami_public_manual_1.6.2.zip"
NITE = "{http://nite.sourceforge.net/}"

SPLITS = {
    "dev": ["ES2011a", "ES2011b", "ES2011c", "ES2011d",
            "IB4001", "IB4002", "IB4003", "IB4004", "IB4010", "IB4011",
            "IS1008a", "IS1008b", "IS1008c", "IS1008d",
            "TS3004a", "TS3004b", "TS3004c", "TS3004d"],
    "eval": ["EN2002a", "EN2002b", "EN2002c", "EN2002d",
             "ES2004a", "ES2004b", "ES2004c", "ES2004d",
             "IS1009a", "IS1009b", "IS1009c", "IS1009d",
             "TS3003a", "TS3003b", "TS3003c", "TS3003d"],
}
HREF = re.compile(r"#id\(([^)]+)\)(?:\.\.id\(([^)]+)\))?")


def read_words(zf, name):
    """Return (ordered token list, id -> index) for one words.xml file."""
    root = ET.fromstring(zf.read(f"words/{name}"))
    toks = []
    for el in root:
        tag = el.tag.replace(NITE, "")
        toks.append({"id": el.get(f"{NITE}id"), "tag": tag,
                     "text": (el.text or "").strip(),
                     "punc": el.get("punc") == "true"})
    return toks, {t["id"]: i for i, t in enumerate(toks)}


def join(tokens):
    text = ""
    for t in tokens:
        if t["tag"] != "w" or not t["text"]:
            continue
        if t["punc"] or not text:
            text += t["text"]
        else:
            text += " " + t["text"]
    return text


def convert_meeting(zf, mtg, names):
    segments = []
    for spk in sorted({n.split(".")[1] for n in names
                       if n.startswith(f"segments/{mtg}.")}):
        toks, index = read_words(zf, f"{mtg}.{spk}.words.xml")
        root = ET.fromstring(zf.read(f"segments/{mtg}.{spk}.segments.xml"))
        for seg in root.iter("segment"):
            picked = []
            for child in seg.iter(f"{NITE}child"):
                m = HREF.search(child.get("href"))
                a, b = m.group(1), m.group(2) or m.group(1)
                picked += toks[index[a]:index[b] + 1]
            segments.append({"session_id": mtg, "speaker": spk,
                             "start_time": seg.get("transcriber_start"),
                             "end_time": seg.get("transcriber_end"),
                             "words": join(picked)})
    return segments


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--split", default="eval", choices=sorted(SPLITS))
    p.add_argument("--raw", default="data/raw/ami")
    p.add_argument("--out", default="data/ami")
    a = p.parse_args()

    zpath = fetch(URL, Path(a.raw) / "ami_public_manual_1.6.2.zip")
    with zipfile.ZipFile(zpath) as zf:
        names = zf.namelist()
        segments = []
        for mtg in SPLITS[a.split]:
            segments += convert_meeting(zf, mtg, names)
    write_outputs(segments, a.out)


if __name__ == "__main__":
    main()
