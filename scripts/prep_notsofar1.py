"""NOTSOFAR-1 dev references -> data/notsofar1_dev/ref.json (SegLST).

Downloads only the per-meeting transcripts (gt_transcription.json and
gt_meeting_metadata.json, ~200 KB each) from the public Hugging Face mirror,
not the audio. NOTSOFAR-1 is CC BY 4.0.

    python scripts/prep_notsofar1.py
    python scripts/prep_notsofar1.py --version 240825.1_dev1 --split dev_set

session_id is the meeting id (MTG_xxxxx). Each meeting was recorded by
several devices that share this one transcript, so a system run on one
device's audio must write hypotheses with session_id = the meeting id.
NOTSOFAR-1 defines no UEM; the whole meeting is scored.

Annotation tags (<ST/> segment-truncation, <FILL/>, <FILLlaugh/>, <UNKNOWN/>,
<BA/>, <ISSUE/>, ...) are removed, as the official NOTSOFAR scoring does;
<PName>x</PName> keeps x. Utterances left empty (laughs, fillers) are dropped.
Pass --keep-tags to keep the text exactly as annotated.
"""
import argparse
import json
import re
import urllib.request

from _prep_common import fetch, write_outputs

HF = "https://huggingface.co"
REPO = "datasets/microsoft/NOTSOFAR"
TAG = re.compile(r"<[^>]*>")


def list_meetings(split, version):
    url = f"{HF}/api/{REPO}/tree/main/benchmark-datasets/{split}/{version}/MTG"
    with urllib.request.urlopen(url, timeout=60) as r:
        return sorted(x["path"].rsplit("/", 1)[1] for x in json.load(r)
                      if x["type"] == "directory")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--split", default="dev_set")
    p.add_argument("--version", default="240825.1_dev1",
                   help="release folder; 240825.1_dev1 is the latest dev set")
    p.add_argument("--raw", default="data/raw/notsofar1_dev")
    p.add_argument("--out", default="data/notsofar1_dev")
    p.add_argument("--keep-tags", action="store_true",
                   help="keep <ST/>, <FILL/>, ... annotation tags in the text")
    a = p.parse_args()

    base = f"{HF}/{REPO}/resolve/main/benchmark-datasets/{a.split}/{a.version}/MTG"
    segments, durations = [], {}
    for mtg in list_meetings(a.split, a.version):
        gt = fetch(f"{base}/{mtg}/gt_transcription.json",
                   f"{a.raw}/{mtg}/gt_transcription.json")
        meta = fetch(f"{base}/{mtg}/gt_meeting_metadata.json",
                     f"{a.raw}/{mtg}/gt_meeting_metadata.json")
        durations[mtg] = json.load(open(meta))["MeetingDurationSec"]
        for u in json.load(open(gt)):
            segments.append({"session_id": mtg, "speaker": u["speaker_id"],
                             "start_time": u["start_time"],
                             "end_time": u["end_time"],
                             "words": u["text"] if a.keep_tags
                             else TAG.sub(" ", u["text"])})
    write_outputs(segments, a.out, durations)


if __name__ == "__main__":
    main()
