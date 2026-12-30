# Staging annotation page

A page where lab experts stage tubules (or review outlines) one crop at a
time. It collects training labels for the staging model. From 2026-11-16 it is
**hosted** for outside annotators (decision 028; setup and syncing in
[HOSTING.md](HOSTING.md)). Before that it ran on this workstation only
(decision 021). `/` is an illustrated guide for annotators; the page itself is
at `/app`.

**Once hosted, the server's database is the live one.**
- Before training, or whenever you want fresh labels here, run `scripts/sync.sh pull`.
- Every command below that writes to the workspace (`prepare`, `paper_import`,
  `eyespy review`/`train`, `round1.review`/`overlay`, `clickmaps backfill`) runs
  between `scripts/sync.sh checkout` and `scripts/sync.sh checkin`.
- The local page refuses to start on a hosted workspace unless it is checked out.

## Start and stop

```bash
scripts/annotate.sh                # start in the background and open the page
pkill -f staging.annotate.server   # stop (writes a final backup)
```

The server keeps running when the terminal closes. It does not restart after a
reboot; run `scripts/annotate.sh` again. Only this computer can open the local
page (`http://127.0.0.1:8765/app`; the guide is at `/`).

To refresh the guide's pictures after changing the page:
`PYTHON_WITH_PLAYWRIGHT scripts/make_guide_screenshots.py WORKSPACE` (works on a
throwaway copy of the database; pictures go to the Git-ignored `WORKSPACE/guide/`).

## For annotators

1. Type your name and choose **Staging**, **Segmentation review** or **Model review**. There is
   no password; the name only labels your work. To look around without saving
   anything, click **Just look around (guest)** instead (see *Guest mode* below).
2. Press a key and the page saves it and moves on:

   | Key | Stage | Key | Stage |
   |---|---|---|---|
   | 1 | I | 7 | VII |
   | 2 or 3 | II–III | 8 | VIII |
   | 4 | IV | 9 | IX |
   | 5 | V | 0 | X |
   | 6 | VI | - | XI |
   | B | Can't stage / bad crop | = | XII |

   → or Space skips, ← goes back, Delete clears your label, O hides the
   outline, the mouse wheel zooms.
3. Other people's stages are **not shown** (decision 031), so each stage is
   independent. Everyone can stage every tubule; disagreement is data, not an
   error.
4. **Log out** when you finish. That saves a CSV of all labels.

**Lists.** "Not staged by me" (default) shows tubules nobody has staged first,
then the rest. In staging, Annotate opens on a Priority Scoring Sample: the first
one with tubules you have not staged, or all sections once both are done
(decision 032). After a reload the tab keeps the section and list it had. Staging shows accepted (unflagged) crops only; segmentation
review shows every candidate.

**Guest mode** (owner, 2026-11-17). For people who only want to look. The page
works as normal, but labels stay in the browser tab and are **never sent to the
server** as they are made. A banner says so throughout. On **Log out** the guest
is asked whether to save them: typing a name saves them under that name (a normal
session is opened, the labels are written, and it logs out with the usual CSV);
leaving it empty discards them. Closing or reloading the tab, or a page update,
discards them too. Correcting paper readings (F / T) needs a named login.
"Guest" is reserved and cannot be used as an annotator name.

**Anonymous labels** (decision 030, 2026-11-17). The page never shows who gave
which label, and since decision 032 (2026-11-24) no name appears anywhere on the
page: the start page lists none and Progress has no *By annotator* table. There is
no password, so a name is all that keeps one person's labels (and My Tubules) from
another; keeping names off the page keeps that working. *Labels per stage* splits each stage into on-screen and paper labels and leaves out the
priority scoring samples. Model-review scores are pooled over all reviewers, and there is no CSV download
on the page. The server enforces this: `/api/labels` carries no names, only
whether a label is the caller's own; `/api/progress` counts per origin, not per
person; `/api/config` lists no names; review files are served with names removed.
Names stay in `labels.sqlite`, its backups and the logout exports, which only the
owner sees (`scripts/sync.sh pull`).

**Section map (staging).** On **Progress**, click a section in "By section".
The whole section opens, with each tubule coloured by how many people have staged
it (a paper stage counts as one person): red for 1, yellow for 2, green for 3 or
more, which marks it complete. The map never shows who staged a tubule or which
stage they gave. Uncoloured tubules have not been staged yet, and dark grey ones
are flagged crops that are not staged. Untick **Overlay** (or press O) to see the section as
scanned, without outlines or colours. Click a tubule to open it in Annotate and label it; labelling then carries
on through the list as normal (if the tubule is not in your current list, the
list switches to "All accepted tubules"). **Back to the map** in the Annotate toolbar (or M) reopens
the same map.

**My Tubules (staging, decision 032).** One card per section you have staged,
in the order of Progress, each showing *your own* stages as coloured numerals
on the section (II–III is written "II"; grey = can't stage, dark grey = flagged
crop, uncoloured = not staged by you). Nobody else's stages appear. Tick "Also
show sections you have not started" for the rest. Click a card for the full
map, then a tubule to open it in Annotate: relabel it, or stage one you have
not done to fill in the map; M returns to the map.

**Priority scoring samples (decision 031).** "By section" has two categories:
**Priority Scoring Samples** (`#66_Naive-P61_1.tif` and `#66_Naive-P61_2.tif`, each
in a dark green bubble) and **Training Samples** (every other section; wild-type
sections, `WT_…` files, are listed first, owner 2026-11-20). Annotate
shows nothing about other people on any section. The server enforces this:
`/api/labels` sends neither the name nor the on-screen stage of another person.
Paper readings appear only in the "Paper readings to check" list.

**Segmentation review** shows the crops as a grid, like the original review
sheet (owner, 2026-11-13). Judge the yellow outline. Click a crop or use ← →,
then press a verdict key (1 Good, 2 Merged, 3 Split, 4 Partial / edge, 5 Not a
tubule, 6 Unsure, 7 Outline spills); the next crop is selected. 0 or Delete
clears, O hides outlines, the slider sets the crop size. Dashed borders are
flagged crops. Double-click a crop (or press Enter) for the full-size view;
Esc returns to the grid.

**Paper stages.** Where a hand-staged printout was transferred, a panel shows
the handwritten mark and the machine reading. If the reading is wrong press
**F** then the stage written on the paper; if right, press **T**. This corrects
the transcription of the paper, which is separate from your own stage. The
"Paper readings to check" list holds the doubtful readings.

**On a phone (2026-12-28).** The same page works on a phone; no app needed.
`static/mobile.css` applies only to screens up to 760 px wide (or a touch
screen under 500 px tall, a phone held sideways); the desktop layout is
unchanged. The sidebar becomes a top bar with a **Menu** button. Annotate
fits the screen: the crop on top, the stage buttons under it (on the right
when the phone is sideways). Tap a stage to label and move on; **Clear**
removes your label. Pinch or double-tap to zoom, drag to pan; the − + ⟲ ◯
buttons on the picture zoom, reset and switch the outline. Segmentation
review: tap a crop, then a verdict at the bottom; **Clear** and **View full
size** replace the keys. Section maps have − and + to zoom so tubules are big
enough to tap. Phones skip the background download of every section map
(about 30 MB); each map loads when opened.

## Model review

**Model review shows the models only** (owner, 2026-12-14; decision 035): the
Overview page, with no Annotate, Progress or Keys & help. Nothing is labelled
in this mode.

Until 2026-12-14 it was a blind A/B test: reviewers staged a fixed, shuffled
sample of 164 tubules and then saw the paper stage and two models (the last
pair was EyeSpy_v1 vs EyeSpy_v3, run `eyespy-v1-vs-v3`). Those runs and their
answers stay in the database (mode `model_review`), and
`eyespy review --models A B` still writes a run, but the page no longer shows
one.

**Admin** (decision 037). One name, set with `scripts/sync.sh set-admin`, asks
for a password at login. That login gets an Admin page in every mode: a
leaderboard of everyone's labels (on screen, paper, segmentation, model
review), last label, last login and who is online; clicking a person shows
their stages and sections. In Staging mode, hovering over a tubule on a section
map (from Progress, or a section in the Admin page) lists everyone who staged
it and their stage, priority scoring samples included. Nobody else is sent any names or per-person figures.

**Overview** (the Model review page) has two tabs.

- **Method overview** shows a chosen section whole: the paper stages and
  every model of every tested method side by side, stage colours or agreement
  with the paper, plus per-section and overall statistics.
- **EyeSpy (selected strategy)** (decision 027) shows the primary strategy
  only: the ground truth, then one block per version (V1, V2, V3, in order of
  development) with that version's best model on the three sample sections
  (#112 early, #92 middle, #91 late stages). Best = highest exact accuracy over
  all tubules scored for that version. "View all V3 models" opens that
  version's own page: every model, setting and experiment, in the order they
  were saved, with what changed. Below, for the models shown: history (scores,
  training labels, smoothing, class weighting, intervals against the parent
  model and the previous version), per-stage recall and settings. On a version
  page, untick "Comparison models" to hide the class-weighted ones. The page reads
  `review/eyespy/index.json`, written from `Model_Checkpoints/registry.json`.
  Open it directly with `/app#view=overview&tab=eyespy` after logging in
  (add `&version=3` for a version page).

**Clicking a tubule** on any panel of either tab (owner, 2026-11-13) opens a
grid of every tubule of that section with the same stage according to that
panel, wrong ones first. Each card shows the tubule crop with its outline, the
panel's stage, the ground truth and a score: green correct, amber one stage
off, red two or more off. The grid can switch stage, group by the
ground-truth stage instead ("what did the model call the true stage VI
tubules?") and show only correct or only wrong ones. Clicking a card opens
the tubule full size in the same zoomable viewer as Annotate, with every
model's stage for it; ← → step through the grid, O toggles the outline, Esc
goes back. All of this is read-only: nothing is labelled here. The ⤢ next to a
panel's title opens the panel image itself. The click data are
`review/maps/<section>.png` (which tubule is where) and per-tubule stages
(`review/<run>/<section>/stages.json`; the EyeSpy `index.json`). Runs made
before 2026-11-13 were backfilled once, and checked against their saved
per-section scores, with
`python -m eyespy_spermatogenesis.staging.annotate.clickmaps backfill WORKSPACE`;
newer runs write them automatically.

Saving a new EyeSpy version (adds three models: plain, smoothed, class
weighted; never overwrites an earlier version). New on-screen labels are
exported to a dated snapshot and embedded first (about 15 min per 300 crops
on the RTX 4060):

```bash
B=/mnt/20TB_A/Adam/EyeSpySpermatogenesisRebooted
E=$B/staging-eyespy/web-YYYY-MM-DD
export HF_HUB_CACHE=$B/models/hf-cache HF_HUB_OFFLINE=1
.venv/bin/python -m eyespy_spermatogenesis.staging.round1.data \
  outputs/staging-annotation-2026-11-06-01 $E/data --origin web
M=eyespy_spermatogenesis.staging.round1.embed
.venv/bin/python -m $M $E/data $E/embeddings --model h-optimus-0 --views s05_raw
.venv/bin/python -m $M $E/data $E/embeddings --model h-optimus-0 --views s05_raw --tta d4
.venv/bin/python -m $M $E/data $E/embeddings --model dinov2-l --views s1_raw --tta d4
.venv/bin/python -m eyespy_spermatogenesis.staging.eyespy train --version 3 \
  --source $B/staging-round1/data:$B/staging-round1/embeddings \
  --source $E/data:$E/embeddings \
  --workspace outputs/staging-annotation-2026-11-06-01 --note "what changed"
```

A model trained outside `train` (such as the 2026-12-14 AI-label
experiments) gets its sample panels from its saved predictions:
`eyespy panels --workspace WORKSPACE --model NAME` (repeatable; then
`scripts/sync.sh push-files`).

Label experiments save one plain model tagged "experiment" (the version
page's Experiments box hides them): `--experiment SLUG` with source options
`:shift=N` (move every label of that source N stages; −1 = one earlier) and
`:weight=W` (its tubules count W times in training), e.g.
`--source $E/data:$E/embeddings:shift=-1:weight=3 --experiment web-shift-1-weight-3`.

A new version gets its own block and page by itself. The "model in use" badge
and the newer-sections line come from `index.json`; rebuild it with
`eyespy index` if they are missing.

The newest snapshot of on-screen labels replaces older ones (pass only one
`web-*` source); a tubule labelled in two sources stops the run. Reload the
page afterwards; no server restart is needed.

Adding a review run for the older round 1–3 methods (after `round1.evaluate`; restart the server afterwards):

```bash
R=/mnt/20TB_A/Adam/EyeSpySpermatogenesisRebooted/staging-round1
.venv/bin/python -m eyespy_spermatogenesis.staging.round1.review \
  $R/data $R/embeddings outputs/staging-round1-2026-11-09-01 outputs/staging-annotation-2026-11-06-01
.venv/bin/python -m eyespy_spermatogenesis.staging.round1.overlay \
  $R/data $R/embeddings outputs/staging-round1-2026-11-09-01 outputs/staging-annotation-2026-11-06-01 \
  --method "Step 1: Yeongseok paper labels; frozen features + classifier"
```

When the results hold more than two extractors, pick the A/B pair with
`--models` (round 3, ⚠ UNI2-h is research only, decision 025):

```bash
.venv/bin/python -m eyespy_spermatogenesis.staging.round1.review \
  $R/data $R/embeddings outputs/staging-round3-2026-11-11-01 outputs/staging-annotation-2026-11-06-01 \
  --models uni2-h h-optimus-0
.venv/bin/python outputs/staging-round3-2026-11-11-01/overview.py outputs/staging-annotation-2026-11-06-01
```

Runs drawn with the same seed from the same labels sample the same tubules,
and answers are stored per tubule, so one pass of answers scores every such
run. The page's Annotate tab uses the newest run.

## Where the data is

Everything is in the workspace folder, e.g.
`outputs/staging-annotation-2026-11-06-01/` (Git-ignored):

| Path | Contents |
|---|---|
| `labels.sqlite` | Current labels (one per person per tubule) and an append-only `events` log of every change |
| `backups/` | Database + CSV copies at start-up, every hour, and at shutdown |
| `exports/` | A CSV per log-out (with names; never downloadable from the page) |
| `images/` | Display JPEGs and outline PNGs (viewing only; not for analysis) |
| `paper/` | Snippets of handwritten marks |
| `review/<run>/` | Overview panels and statistics for each model-review run |
| `review/eyespy/` | EyeSpy tab panels and `index.json` (from `Model_Checkpoints/registry.json`) |
| `guide/` | Screenshots for the guide at `/` (`scripts/make_guide_screenshots.py`) |
| `HOSTED.json`, `CHECKOUT.json` | Hosted workspace / checkout in progress (`scripts/sync.sh`, decision 028) |
| `review/maps/`, `review/sections/` | Click maps (which tubule is where) and overview images per section, for the Overview click-through and the Progress section map |

Use the newest file in `exports/` or `backups/`. CSV columns: `mode,
source_name, source_sha256, candidate_label, tubule_id, recommended, annotator,
origin (web|paper), value, paper_read_flags, paper_transcription_checked_by,
created_at, updated_at, source_bounds`. `tubule_id` and `source_bounds` trace
each label to its native source pixels.

## Adding sections (new TIFFs)

New TIFFs must be segmented before they can be staged: the page only shows
candidates from `overview_pipeline` runs.

1. Put the TIFFs in their own folder under `Inputs/` (Git-ignored), e.g.
   `Inputs/Staging set 2/`. Never edit them; outputs go to `outputs/`.
2. Segment them with the v0.5 settings (about 30 s per section):

   ```bash
   scripts/segment_for_staging.sh "Inputs/Staging set 2" tubule-staging-2026-11-06-01
   ```

   It assumes series 0, as for the current sections; check a new scanner's
   files with `inspect_tiff` first.
3. Look at each `source_NN/review_overlay.png`. Optionally review outlines in
   the page's Segmentation mode after step 4.
4. Add the run to the existing workspace (labels are kept; restart the server
   afterwards so the page sees the new sections):

   ```bash
   .venv/bin/python -m eyespy_spermatogenesis.staging.annotate.prepare \
     outputs/tubule-staging-2026-11-06-01 outputs/staging-annotation-2026-11-06-01 --jobs 6
   ```

**No section is ever added twice.** Sections are matched by file contents
(sha256), not by name. A folder may mix new TIFFs with ones already on the page:
`segment_for_staging.sh` skips the known ones before segmenting, and `prepare`
skips any run whose TIFF is already in the workspace from another run. The
existing section keeps its tubules and labels. (Re-segmenting a labelled TIFF
would renumber its candidates, so old labels would point at different tubules;
use a new workspace if you ever need that.) Within the page each person has
one current stage per tubule; changing it replaces the old one, which stays in
the change log.

Each run's images go to their own folder, so several runs share one workspace.

Paper stages from the alignment trial are imported with:

```bash
.venv/bin/python -m eyespy_spermatogenesis.staging.annotate.paper_import \
  outputs/staging-annotation-2026-11-06-01 outputs/paper-alignment-2026-11-06-01 \
  --annotator Yeongseok
```

Re-importing never overwrites a reading a person has checked.

## Paper sheets

The transfer trial and its limits are in
[STAGING_STRATEGY.md](STAGING_STRATEGY.md#paper-annotation-transfer-trial-2026-11-06).
Sheets 2–8 (2026-11-09) used the v2 workflow in
`outputs/paper-alignment-2026-11-09-01/` (see its `RUN_NOTES.md`). For a new
sheet:

1. `.venv/bin/python scripts/check_new_staging_inputs.py` lists sheets and
   TIFFs not yet on the page. A new TIFF must be segmented and added first
   (above). A re-photo of an imported sheet goes in that folder's
   `duplicates.json` instead.
2. `paper_align_v2.py PHOTO RUN_SOURCE_DIR OUT_DIR` registers the photo and
   assigns marks. Check `overlay_on_overview.png` and that the mark count is
   close to the sheet's legend total.
3. `transcribe_sheets.py prep PHOTO OUT_DIR` writes upright contact sheets;
   write `transcription.txt` (format in the script), check that the page reads
   upright (VIII, not IIIV; else read it rotated or use `--flip`), then
   `transcribe_sheets.py apply OUT_DIR` and compare the counts with the legend.
4. Import with `paper_import` as above.

The v2 script's own numeral reads are not reliable; the transcription step
replaces them.

**Sheets without circles or a legend** (the ten microscope-staged sheets of
2026-12-04) use `outputs/paper-alignment-2026-12-04-01/` instead:
`paper_align_v3.py all`, `transcribe_v3.py prep`, read by eye into
`transcription.txt`, `second_look.py` (a classifier trained on the other sheets
re-reads every mark; look again at what it disputes), `transcribe_v3.py apply`,
`checks.py`, then `paper_import`. See its `RUN_NOTES.md`.
