# Team TODO

*Characterizing Semantic Significance of Word Recognition Errors* (11-751/18-781)

The code is done: alignment, every scorer (including NLI), and the scripts for perturbations, agreement and the results table. It runs on the toy example and its tests pass. **What's left is running it on real data and writing the paper.** The detailed technical checklist is in [README_TODO.md](README_TODO.md); this file covers who does what.

Owners are a first guess. Swap freely, but update this file when you do.

---

## Everyone: first steps

- [ ] Set up the environment (see [semscore/README.md](semscore/README.md)) and run `python -m pytest -q`. It should report 19 passed
- [ ] Run the pipeline once on the toy example to see what the outputs look like:
  ```bash
  python scripts/run_all.py --corpus example --system example \
      --ref examples/ref.json --hyp examples/hyp.json --scorers all
  ```
- [ ] Use the shared layout. These folders are git-ignored, so share them on the cluster, not through git:
  ```
  data/{corpus}/ref.json        references (SegLST JSON)
  hyps/{system}/{corpus}.json   system outputs (SegLST JSON)
  results/{corpus}/{system}/    written by run_all.py
  ```
- [ ] Rate the pairs for the human study (§7) once Jihyun sends the sheet. All 4 people rate every pair

**Corpora:** NOTSOFAR-1 (main), DiPCo (second), AMI (optional third), Mixer 6 (only if there's time). Nothing else in `datasets.txt` is needed.

**Biggest blocker:** no system outputs exist yet. William asks Prof. Cornell first (see below).

---

## Justin: data and references

Hands off to: William (needs refs to score), Myra (needs refs for perturbations)

- [x] Convert NOTSOFAR-1 dev references to SegLST → `data/notsofar1_dev/ref.json` (no UEM: NOTSOFAR-1 doesn't define one). 36 meetings, 3.7 h, 56.9k words, release `240825.1_dev1`
- [x] Convert DiPCo references → `data/dipco/ref.json`. Dev + eval, 10 sessions, 5.3 h, 58.8k words
- [x] *(optional)* AMI → `data/ami/ref.json`. Full-corpus eval split, 16 meetings, 8.9 h, 88.9k words
- [ ] Choose a fixed list of evaluation sessions per corpus, mixing low- and high-overlap recordings → `data/{corpus}/sessions.txt` (commit this). Per-session overlap ratios are in `data/{corpus}/stats.tsv`
- [x] Conversion scripts `scripts/prep_{notsofar1,dipco,ami}.py` (shared helpers in `scripts/_prep_common.py`). These download only the transcripts, never the audio. The corpora aren't in `/work/hdd/bjdh/shared/corpora/` (it holds only FLEURS)
- [ ] Not yet committed: `git add scripts/prep_*.py scripts/_prep_common.py`

**Conversion notes** (for the Data section and for whoever scores):
- Text is kept as transcribed (case and punctuation), so `--normalizer` at scoring time does the normalizing. Annotation tags are removed: NOTSOFAR `<ST/>`, `<FILL/>`, `<UNKNOWN/>`, etc. (the name inside `<PName>` is kept), and DiPCo `[noise]`, `[unintelligible]`, `[laugh]`. Utterances left empty are dropped. Pass `--keep-tags` to keep them
- NOTSOFAR `session_id` = meeting id (`MTG_xxxxx`). Each meeting was recorded by several devices that share one transcript, so **hyps must use the meeting id as `session_id`, not the device recording name**
- NOTSOFAR segments often split a sentence (apparently where `<ST/>` appears), but the pipeline re-splits utterances at gaps > 2 s, so check `pairs.json` before assuming the scored utterances are fragments
- Self-check: MeetEval tcpWER of ref against itself is 0.00% on all three. `python -m tcpsemer` self-check: **not yet completed on any corpus**. Timed out on the login node, where importing torch from `.venv` on `/work/hdd` took minutes. pytest also timed out, so 19 passed is not confirmed
- The download step in `prep_dipco.py` is untested (the run used already-extracted transcripts)

**Done when:** `ref.json` exists for NOTSOFAR-1 and DiPCo and loads with `python -m tcpsemer -r data/X/ref.json -h data/X/ref.json` (expect 0% error).

## William: system outputs, results table, normalization

Depends on: Justin's refs

- [ ] **First**, email Prof. Cornell to ask whether the system outputs from Tawara et al. can be shared. That could cover both systems at once
- [ ] Otherwise, system 1: pyannote diarization + Whisper → `hyps/pyannote_whisper/{corpus}.json`. Use a cluster GPU (a 6 GB laptop GPU is too small for large-v3)
- [ ] System 2: NOTSOFAR-1 official baseline (CSS + Whisper) or a speech LLM. **Decide by end of week 1**
- [ ] For every (corpus, system): `python scripts/run_all.py --corpus C --system S --scorers all`
- [ ] Main results table: `python scripts/make_table.py results --latex`
- [ ] Normalization experiment (§6): **chime8 is the main scheme** (`_chime8` results). Report the relative change per scorer against raw and `_lower`
- [ ] *(extension)* LLM-based normalizer: save the prompt and model version, and spot-check 50 outputs
- [ ] Write the Setup paragraph of the paper (systems, versions, collar)

**Done when:** `results/notsofar1_dev/{system}/` holds every scorer's file for both systems.

## Myra: scorers and the perturbation experiment (main result)

Depends on: Justin's refs only. Can start before any system outputs exist

- [x] Large embedding model: `BAAI/bge-large-en-v1.5` (`semdist-large` in [semscore/scorers.py](semscore/scorers.py))
- [ ] Get reference utterances by scoring the refs against themselves:
  ```bash
  python scripts/run_all.py --corpus notsofar1_dev --system refonly \
      --hyp data/notsofar1_dev/ref.json --scorers wer
  ```
- [ ] Build the perturbation set (~500 utterances with ≥ 5 words): `python scripts/perturbations.py make --pairs results/notsofar1_dev/refonly/pairs.json --out results/perturb/perturbed.jsonl`
- [ ] Write ~100 paraphrases (LLM-generated is fine, but a person checks every one) → JSONL, passed in with `--paraphrases`
- [ ] Score all scorers: `python scripts/perturbations.py score --set results/perturb/perturbed.jsonl --out results/perturb --scorers all`
- [ ] Perturbation AUC table with bootstrap CIs, plus box plots of `d` by edit type
- [ ] Context analysis: compare k = 0/1/3 on short replies (≤ 3 words), as the report promises
- [ ] Write the perturbation-results section of the paper

**Done when:** the AUC table and box plots are in `results/perturb/` and include `nli`.

## Jihyun: scorer agreement, human study, paper owner

Depends on: William's results for agreement. The human study can start now

- [ ] Agreement (§5): `python scripts/agreement.py results/{corpus}/{system} --a wer --b semdist-minilm` for each results folder
  - correlation heatmap, overlap vs. non-overlap split
  - pick 3–5 pairs where WER and the semantic scores disagree, to use as qualitative examples
- [ ] Human study (§7):
  - [ ] Write a one-paragraph guideline (5 = meaning preserved, 1 = contradicts or omits the main point) with 3 worked examples
  - [ ] Sample 120 aligned pairs, stratified by WER bucket; show every rater the same preceding reference context
  - [ ] Build a spreadsheet with REF, context, HYP, a 1–5 rating, and a comment column. Hide all automatic scores
  - [ ] Collect all 4 people's ratings, then compute Krippendorff's α and each scorer's Kendall τ against the mean rating
- [ ] Paper owner:
  - [ ] Bring `proposal.tex` in line with the submitted midpoint PDF (the PDF has the NLI scorer and other text that the `.tex` lacks)
  - [ ] Drop or redefine the "speaker swap" perturbation in the paper (scorers only see text, so it can't be tested)
  - [ ] Assemble the final tables and figures, and track page limits and deadlines

**Done when:** the heatmap, qualitative examples and the human-agreement table are in the paper.

---

## Perturbation edits (v2)

- Rewritten: balanced by (edit count, reference length); ambiguous antonyms, question negations and non-name entities removed; `content_drop` and `multi` added as longer meaning-changing edits
- [ ] Hand-check `results/perturb_v2_draftpara/spot_check.csv` (up to 50 per edit type) and report the label-error rate. Known weak spots: `content_drop` can be ungrammatical or drop little; some negations still read oddly; `number` (about 20-30) and `entity` (about 30) are small
- [ ] Check the 106 drafts in `annotations/paraphrases_draft.jsonl` (set `ok` to true/false and `checked_by`), then rerun `scripts/slurm/perturb.sbatch`. Until then `results/perturb_v2/` has no paraphrases, and `perturb_v2_draftpara/` is preliminary
- `annotations/rating_guideline.md`: draft, examples are invented

## Timeline

| Week | Goal |
|---|---|
| 1 | NOTSOFAR-1 refs (Justin); outputs from Cornell or a first Whisper run (William); perturbation set built (Myra); rating guideline and sheet drafted (Jihyun) |
| 2 | Full NOTSOFAR-1 runs → main table, perturbation AUCs, heatmap |
| 3 | DiPCo + second system, normalization, human ratings collected |
| 4 | Paper writing and polish |

**If time runs short, cut from the bottom:** NOTSOFAR-1 + one system → perturbations → agreement → DiPCo → normalization → human study.
