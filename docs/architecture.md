# VideoSynthApp — Code Architecture

> The *code/system* map. For the *conceptual* design (nesting phases, outcomes, the
> generalized change model, species biology) see [content_pipeline_design.md](content_pipeline_design.md).
> For the full build plan and rationale see [build_plan.md](build_plan.md).
> This doc is kept in sync as the build proceeds.

## The system in one paragraph

VideoSynthApp is two decoupled loops that share one SQLite catalog. The **Clip Detector**
(nightly) pulls each nest box's footage from the NVR, finds the interesting moments, judges
what's in them with Claude Vision, and writes everything to the catalog. The **Video Producer**
(triggered) reads the catalog, decides when a box has enough good material, and assembles a
finished story video staged for review. The catalog is the only thing the two loops share.

## Three technologies, three jobs

| Technology | Where / cost | Job |
|---|---|---|
| **YOLO** (custom 1-class "Bird" model) | Local GPU, ~free | **Detector.** Finds *where* a moment is worth looking at — in every phase. Empty nest: presence = event. Occupied nest: *changes* in per-frame bird count = event. Counting = tallying detection boxes above `bird_confidence` (approximate — good for direction of change, not exact headcount). |
| **Claude Vision** (Haiku 4.5 default) | Anthropic API, pay-per-token | **Judge.** Interprets *what* is in each candidate clip: species, behavior, quality, egg/chick count, notable events, suggested phase. Only ever sees the ~6 frames of the clips YOLO flagged — never scans whole days. |
| **Claude text/reasoning** | Anthropic API, pay-per-token | **Editor.** Assembles clips into a story from catalog metadata (not pixels). Carries an editorial rubric in its system prompt. Video Producer only. |

Note: the Anthropic API is pay-per-token and is **not** backed by a Claude Max subscription.

### Detecting "another animal" (predators / non-resident species)

A model can only detect classes it was **trained** on. The custom model is 1-class ("Bird"),
and we have **no footage of mammalian predators** (raccoon/snake/squirrel/etc.) to train on — so
training YOLO for them is a cold-start dead end until such footage exists.

- **The only intruder actually observed is the House Wren — which is a bird**, so the existing
  detector already flags it on presence/count; Claude Vision then IDs it as a wren (vs. the
  resident species) to mark the predation beat. No new detection needed for the real threat.
- **For a novel animal never captured, Claude Vision is the detector** — it recognizes animals
  zero-shot (open vocabulary), which YOLO structurally cannot. It's gated behind a cheap trigger
  (YOLO detections today; a general/COCO object pass or a time-sampled "patrol" are options if we
  want night-predator coverage on empty boxes) so it never scans whole days.
- **Bootstrap:** the first time Claude tags a raccoon, that clip becomes the first labeled example.
  Claude (zero-shot, expensive) teaches YOLO (narrow, cheap) via the auto-label loop — once a
  species recurs, YOLO takes over its bulk detection. Cold-start solved without pre-existing data.

**Pixel-diff motion is NOT used as a clip trigger** (`detection.activity.use_motion: false`, the
default). It computes mean frame-to-frame pixel change as a cheap "something moved" signal, but it
cannot distinguish IR sensor grain from a real animal, so on dark/empty footage it fires almost
constantly and collapses the night into one blob. Verified on real BirdBox1 footage: an empty night
IR window went to ~85–100% "activity" from grain alone, while removing it left daytime clips healthy
(driven by real YOLO bird detections). The code and knobs remain for possible daylight-only reuse.

## Folder structure

```
src/
├── common/            # the shared seam — both loops import these
│   ├── config.py          # YAML config loader + dataclasses (was config_loader.py)
│   ├── utils.py           # logging, path, time helpers
│   └── catalog.py         # SQLite interface (the seam between the two loops)
├── clip_detector/     # LOOP 1 (nightly): download → detect → judge → catalog → phase
│   ├── run.py             # orchestrator / CLI entry (was main.py)
│   ├── nvr_client.py      # UniFi Protect download
│   ├── detector.py        # YOLO inference (+ per-frame count/motion signals)
│   ├── signals.py         # count transitions + motion + audio → candidate windows
│   ├── clip_extractor.py  # ffmpeg clip cutting
│   ├── judge.py           # Claude Vision judging
│   ├── autolabel.py       # mine YOLO training data from Claude verdicts
│   └── phase_state.py     # nesting phase / cycle / outcome state machine
├── video_producer/    # LOOP 2 (triggered): readiness → editorial → render → stage → upload
│   └── run.py, readiness.py, editorial.py, render.py, thumbnail.py, staging.py, shorts.py, upload.py, models.py
├── training/          # occasional model training tooling
│   ├── train_model.py
│   └── frame_extractor.py
└── digest/            # existing daily-digest stitch+narrate path, kept
    ├── clip_stitcher.py
    └── narrator.py
```

- **`common/` is the seam.** `catalog.py` + `config.py` are the only modules both loops import.
  Neither loop imports the other.
- **Entry points:** `python -m src.clip_detector.run` (nightly), `python -m src.video_producer.run`
  (triggered). `.bat` wrappers call these for Task Scheduler.

## End-to-end flow (one day's footage)

The catalog is the seam: steps 1–8 write it, steps 9–13 read it.

**NIGHTLY — Clip Detector** (`python -m src.clip_detector.run`, one command, all boxes in parallel):
1. **Download** — NVR → one pre-roll-trimmed 24h MP4 per camera. *[nvr_client]*
2. **Detect** — YOLO per sampled frame → bird count + motion + audio energy (free/local). *[detector]*
3. **Build candidate windows** — anchor on changes in the count/motion/audio series → short clip windows. *[signals]*
4. **Extract clips** — cut short single-camera clips, persist to the durable library. *[clip_extractor]*
5. **Catalog** — upsert one row per clip. *[catalog]*
6. **Judge** — Claude Vision on ~6 downscaled frames/clip → tags + observations. *[judge]*
7. **Phase state** — roll the day's judgments into each box's phase/cycle/outcome. *[phase_state]*
8. **Auto-label** — mine YOLO training data from Claude verdicts. *[autolabel]*

**TRIGGERED — Video Producer** (`python -m src.video_producer.run`):
9. **Readiness** — is a box ready? (quality clips / a beat / weekly floor). *[readiness]*
10. **Editorial** — Claude orders clips into a narrative from metadata. *[editorial]*
11. **Render** — re-encode clips with overlays + concat; Shorts vstack inside+outside → 9:16. *[render/shorts]*
12. **Stage** — thumbnail + video + sidecar JSON to `staging/`; mark clips used. *[thumbnail/staging]*
13. **Upload** (later) — resumable private upload; human flips to public. *[upload]*

## The catalog (SQLite)

A single file `catalog.sqlite` in the data root, opened via Python stdlib `sqlite3` (WAL mode).
Tables (see `common/catalog.py` for the authoritative DDL):

| Table | Purpose |
|---|---|
| `clips` | one row per extracted clip (box, camera, absolute time, signals, path, posting_state) |
| `tags` | Claude Vision judgment per clip (species, behavior, quality_score, notable, description) |
| `observations` | controlled-vocab notable events per clip (predator_at_entrance, hole_peeking, …) |
| `cycles` | one row per brood cycle per box (current_phase, outcome [human-owned], suggested_outcome) |
| `episodes` / `episode_clips` | Video Producer output + which clips each episode used |

## Execution model

One command runs every box; concurrency is governed by `config.yaml` (`max_parallel_downloads`,
`max_parallel_detections`, `decoder_threads`, `judgment.max_clips_per_run`), not by launching
multiple terminals. A shared `model_lock` serializes GPU inference; `decoder_threads` bounds CPU
decode so it never oversubscribes.

## Build status

Milestone 1 (Clip Detector) — code complete, verified offline (synthetic video + stub model):
- [x] Package refactor (flat `src/` → packages above)
- [x] `common/catalog.py` (schema + idempotent write/query API)
- [x] Config extensions (bird_confidence rename + legacy alias, catalog/judgment/autolabel, per-site flags)
- [x] `signals.py` + detector count/motion/audio (`detect_signals_in_video`, `compute_audio_rms`, `build_candidate_windows`)
- [x] `judge.py` (Claude Vision, tool-use) + `autolabel.py` (FP mining) + `phase_state.py`
- [x] `clip_detector/run.py` wiring (catalog, Phase 2.7 judge, Phase 2.8 phase-state+autolabel, clip persistence, `--estimate-cost`)
- [ ] **Live end-to-end verification on real 24h footage** (needs NVR/model/Claude key — see build_plan.md Verification)
- [ ] Task Scheduler entry (`run_pipeline.bat` now calls `python -m src.clip_detector.run`)
- [ ] Video Producer (Milestone 2)
