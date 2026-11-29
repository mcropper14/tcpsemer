"""Fetch one single-channel recording per NOTSOFAR-1 dev meeting.

    python scripts/fetch_notsofar1_audio.py      # data/audio/notsofar1_dev/MTG_*.wav

One device for every meeting keeps session_id = meeting id unambiguous. A
meeting lacking that device is reported and makes the script exit non-zero.
"""
import argparse
import sys
import urllib.error

from _prep_common import fetch
from prep_notsofar1 import HF, REPO, list_meetings


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="dev_set")
    p.add_argument("--version", default="240825.1_dev1")
    p.add_argument("--device", default="sc_meetup_0")
    p.add_argument("--out", default="data/audio/notsofar1_dev")
    a = p.parse_args()
    missing = []
    for m in list_meetings(a.split, a.version):
        url = (f"{HF}/{REPO}/resolve/main/benchmark-datasets/{a.split}/"
               f"{a.version}/MTG/{m}/{a.device}/ch0.wav")
        try:
            fetch(url, f"{a.out}/{m}.wav")
        except urllib.error.HTTPError as e:
            missing.append(f"{m}: {e}")
    if missing:
        sys.exit("missing audio:\n" + "\n".join(missing))


if __name__ == "__main__":
    main()
