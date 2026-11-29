"""DiPCo references -> data/dipco/ref.json (SegLST).

DiPCo (CDLA-Permissive-1.0) ships as one 13.4 GB tarball on Zenodo. The
references need only the transcripts, so by default this streams the archive
and extracts transcriptions/ without storing any audio (~10 min, ~13 GB of
network traffic, a few MB on disk). If the corpus is already unpacked, point
--transcripts at its transcriptions/ folder to skip the download.

    python scripts/prep_dipco.py                     # dev + eval (10 sessions)
    python scripts/prep_dipco.py --split dev --out data/dipco_dev
    python scripts/prep_dipco.py --transcripts /path/to/Dipco/transcriptions

Start/end times are identical for every device in the release, so the
close-talk times are used. [noise], [unintelligible] and [laugh] tags are
removed (pass --keep-tags to keep them); utterances left empty are dropped.
"""
import argparse
import json
import re
import subprocess
from pathlib import Path

from _prep_common import write_outputs

URL = "https://zenodo.org/api/records/8122551/files/DipCo.tgz/content"
TAG = re.compile(r"\[[^\]]*\]")


def hms(s):
    h, m, x = s.split(":")
    return int(h) * 3600 + int(m) * 60 + float(x)


def download(raw):
    raw = Path(raw)
    tdir = raw / "Dipco" / "transcriptions"
    if not tdir.exists():
        raw.mkdir(parents=True, exist_ok=True)
        print(f"streaming {URL} (13.4 GB), extracting transcriptions only ...")
        subprocess.run(f"curl -sL --fail '{URL}' | tar xzf - -C '{raw}' "
                       "--wildcards '*transcriptions*'", shell=True, check=True)
    return tdir


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--split", default="all", choices=["all", "dev", "eval"])
    p.add_argument("--raw", default="data/raw/dipco")
    p.add_argument("--transcripts", default=None,
                   help="existing Dipco/transcriptions folder (skips download)")
    p.add_argument("--out", default="data/dipco")
    p.add_argument("--keep-tags", action="store_true")
    a = p.parse_args()

    tdir = Path(a.transcripts) if a.transcripts else download(a.raw)
    splits = ["dev", "eval"] if a.split == "all" else [a.split]
    segments = []
    for split in splits:
        for f in sorted((tdir / split).glob("S*.json")):
            for u in json.load(open(f)):
                ref = u.get("ref", "close-talk")
                text = u["words"] if a.keep_tags else TAG.sub(" ", u["words"])
                segments.append({"session_id": u["session_id"],
                                 "speaker": u["speaker_id"],
                                 "start_time": hms(u["start_time"][ref]),
                                 "end_time": hms(u["end_time"][ref]),
                                 "words": text})
    write_outputs(segments, a.out)


if __name__ == "__main__":
    main()
