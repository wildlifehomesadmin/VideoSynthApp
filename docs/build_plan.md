# Plan — Wildlife Homes Autonomous Content Pipeline

## Context

VideoSynthApp today is a **presence detector**: YOLO answers "is a bird in frame?",
windows merge, clips cut, stitch into a daily digest, then get deleted. That only
tells a story while a box is empty-ish (Prospecting→Laying). Once a bird occupies a
nest, presence is constant, so a run returns ~24h of "bird present" — which is why
the pipeline stopped being run nightly.

The goal is to extend it into an autonomous YouTube content pipeline for the Wildlife
Homes channel: sift all boxes every day, understand what phase each nest is in, keep
and tag the interesting moments, and — when a box has accrued enough good material —
assemble a 5–10 min per-box story episode (natural audio + sparse text overlays),
staged for manual publish. The conceptual/biology design is captured in
[docs/content_pipeline_design.md](../../../../d:/ClaudeProjects/VideoSynthApp/docs/content_pipeline_design.md);
this file is the build plan.

**Key reframing:** the "model that decides what's interesting in occupied phases" is
NOT a new trained YOLO — it's a **foundation vision model (Claude vision via API)**.
The existing YOLO is repurposed as the cheap *funnel* (per-frame count + motion/audio
energy over 24h locally) that reduces a day to ~30–200 candidate moments; Claude
vision judges only those.

### Decisions locked with the user
- Producer trigger = **readiness + weekly floor** (build when a box has enough
  quality clips or just hit a beat like hatch/fledge; guarantee ≥1/week if material exists).
- Build order = **Clip Detector first** (phase-aware detection + catalog + stop deleting clips).
- Video Producer runs on the **Windows PC** (where clips + catalog + GPU live); Linux stays live-streaming only.
- **Music deferred** (natural audio + text overlays; leave a render seam for a bed later).
- Upload **staged for manual publish** initially (unaudited API projects are locked to `private`).

### Claude usage, billing, and the database (resolved)
- **Two separate billing systems.** The Max subscription covers *interactive* Claude.ai /
  Claude Code (including building this). The Anthropic **API** (raw SDK, `messages.create`)
  is *pay-per-token* and is what the judgment + editorial layers use — the Max plan does
  **not** back these programmatic calls (routing them through headless Claude Code is
  possible but hits Max usage caps and yields an agent, not clean structured output).
- **Keep YOLO for detection — do NOT replace it with Claude vision.** YOLO runs locally on
  the RTX 3080 Ti over ~86,400 sampled frames/camera/day at zero marginal cost; it's the
  funnel. Claude vision only judges the ~30–200 survivors. Vision-on-every-frame would be
  millions of API calls/day (thousands of $/day + rate limits). YOLO is not a Claude model,
  so Max is N/A — it's the user's own GPU.
- **Judgment layer cost controls (build these in):** Haiku 4.5 ($1/$5 per 1M) for bulk
  judging, escalate only notable clips to Sonnet 4.6 / Opus 4.8; use the **Batches API**
  (50% off, async ≤24h — fits the nightly cadence); **prompt-cache** the shared phase
  context; **downscale frames to ~512px** (image tokens dominate). Rough early cost
  (~4 bird boxes) is well under $100/mo; scaling to 20 cameras is a knob (frames/clip,
  model routing, judging only top candidates).
- **The database is SQLite — a real relational DB that lives in one file (no Docker, no server).**
  SQLite has real tables, columns, rows, `SELECT`/`JOIN`/`INDEX`, and foreign keys — everything
  Postgres/MySQL have. The *only* difference is the whole database (all tables + rows) is stored
  in a single file the program reads directly, instead of a separate server process. (Like an
  Excel workbook holding many sheets, but a genuine SQL database.) `catalog.sqlite` lives in the
  data root next to clips/output; both loops open it via Python stdlib `sqlite3`.
- **It fully handles the multi-box / multi-cycle scale.** The data model is properly relational:
  a `cycles` table = one row per brood cycle per box (a box with 3 broods this year = 3 rows),
  a `clips` table = many rows per cycle, `tags`/`observations`/`episodes` linked by foreign keys.
  "Many cycles over time" = "many rows in `cycles`" — exactly what a table is for. SQLite scales
  to terabytes / billions of rows (it runs inside every phone and browser); a few hundred clips a
  night for years is trivial. Server DB (Postgres) is only worth it with multiple machines writing
  concurrently — you have one machine, so a file DB is zero-admin and correct.

## Architecture — two decoupled loops sharing one SQLite catalog

Same repo, same venv, one `catalog.sqlite`. The two loops run at different times and
meet only at the catalog (WAL mode covers rare overlap). (Naming: the **Clip Detector**
loop = Milestone 1; the **Video Producer** loop = Milestone 2+. "Harvester"/"Producer"
below refer to these two loops respectively.)

- **Clip Detector (nightly, deterministic)** — extends existing `main.py`: download →
  phase-aware event detection → extract + **persist** clips → Claude-vision judge/tag →
  write catalog → update per-box phase state. Produces a growing tagged clip library;
  makes no finished videos.
- **Video Producer (triggered, editorial)** — new sibling entrypoint: reads catalog, decides
  when a box is "ready", selects+orders clips via a Claude editorial pass (metadata
  only), renders with drawtext overlays, stages video + sidecar JSON for review, later
  uploads. Never modifies Clip Detector modules.

Reused existing code: `nvr_client.download_video`, `frame_extractor.extract_frames_uniform`,
`clip_stitcher` concat backbone + `_write_concat_list`, `narrator.py` anthropic SDK
pattern, `utils.*`, and `linux/yt_broadcast.py` OAuth (already authorizes `videos().insert()`).

---

## End-to-end flow (follow one day's footage the whole way through)

This is the single map of the whole process. **The catalog (SQLite) is the seam** — steps 1–8
write it, steps 9–13 read it. This walkthrough is also the centerpiece of `docs/architecture.md`.

**NIGHTLY — Clip Detector loop** (`python -m src.clip_detector.run`, one command, all boxes in parallel):
1. **Download** — NVR → one pre-roll-trimmed 24h MP4 per camera (inside + outside per box). *[nvr_client]*
2. **Detect** — YOLO on each sampled frame → per-frame bird **count** (+ motion + audio energy), free/local. *[detector]*
3. **Build candidate windows** — from the count/motion/audio number-series, anchor on **changes**
   (count up/down, spikes) → many **short** clip windows (mode `auto`/`arrivals`/`activity`). *[signals]*
4. **Extract clips** — cut the short single-camera clips and **persist** them to the durable library. *[clip_extractor]*
5. **Catalog** — upsert one row per clip (box, camera, absolute time, signals, path). *[catalog]*
6. **Judge** — Claude Vision on ~6 downscaled frames/clip → species, behavior, quality, egg/chick
   count, observations, suggested phase → write tags + observations. *[judge]*
7. **Phase state** — roll the day's judgments into each box's nesting phase + cycle + suggested
   outcome (the story state machine). *[phase_state]*
8. **Auto-label** — mine YOLO training data from Claude's verdicts (FP negatives / confirmed
   positives) → `training/auto_labeled/`. *[autolabel]*

**TRIGGERED — Video Producer loop** (`python -m src.video_producer.run`, separate schedule):
9. **Readiness** — query catalog: is a box ready? (enough quality clips since last episode /
   a beat like hatch-fledge / weekly floor). *[readiness]*
10. **Editorial** — Claude text reads the selected clips' **metadata** + box history → ordered
    clip list + overlays + chapters + title/description + continuity summary. *[editorial]*
11. **Render** — re-encode selected clips with drawtext overlays + concat. **Shorts** additionally
    **vstack the inside+outside pair** (the old Phase 2.5 code, relocated here) → 9:16. *[render / shorts]*
12. **Stage** — pick thumbnail, write video + sidecar JSON to `staging/`; mark clips used. *[thumbnail / staging]*
13. **Upload** (later phase) — resumable **private** upload + thumbnail; you flip to public. *[upload]*

### Fate of the current stitched highlights (Phase 2.5)

Phase 2.5 (vstack inside+outside → `stitched_highlights/`) is a **rendering** step, so it moves
into the **Video Producer's Shorts renderer** (step 11) and is **retired from the nightly detector**.
Today it stitches *every* detection window blindly (hundreds of wasteful clips in occupied phases);
relocated, it stitches only **judged, selected** clips. The vstack code (`_extract_vstack_highlights`)
is the reusable core; the catalog's per-clip camera + absolute time lets the renderer find the
matching inside+outside pair on demand. `stream_stitched`/`stream_position` survive as inputs to
that renderer (which camera goes on top). **Transition:** keep Phase 2.5 behind its flag until the
Shorts path exists, then move the code and remove Phase 2.5 — parallel temporarily, then merged.

---

## Technology responsibilities (who does what)

Three distinct technologies, three distinct jobs. This is the most important thing to keep
straight: **the detector never changes — YOLO detects in every phase. Claude Vision does
not detect; it interprets what YOLO already found.**

| Technology | Where / cost | Role | Answers | Phases |
|---|---|---|---|---|
| **YOLO** (custom model) | Local GPU, free | **Detector / funnel** — finds candidate moments | "WHERE is a moment worth looking at?" | **All phases.** Empty→Laying: raw *presence* = event. Occupied: *changes* in per-frame count (1→2 arrival, 2→1 departure, 1→0 unattended) + motion/audio spikes = event. |
| **Claude Vision** (Haiku 4.5 default, escalate to Sonnet/Opus; API, per candidate clip) | API pay-per-token | **Judge / interpreter** — labels what's in a candidate | "WHAT is happening, is it good, and what phase is this?" species, behavior, quality, egg/chick count, notable events, suggested phase | **All phases (interpretation).** Only ever sees the ~6 frames of clips YOLO flagged — never scans 24h. |
| **Claude text/reasoning** (API, per episode/short) | API pay-per-token | **Editor** — assembles the story | "HOW do we order these into a compelling video?" selection, order, overlays, titles, chapters, continuity | Video Producer only. Carries a **story model** (editorial rubric in its system prompt: arc, tension/payoff, chronology, variety, season stage) and builds the narrative from clip **metadata** — it doesn't need pixels because the judge already turned them into rich tags. Uses vision once, lightly, to pick a thumbnail. |

**Key clarifications:**
- **You already have a detector for the occupied phases — it's YOLO.** You do NOT need a new
  trained model. The occupied-phase work is *reinterpreting YOLO's output* (count transitions +
  motion/audio) as change instead of presence — signal-processing code, not ML training.
- **Claude Vision is NOT the occupied-phase detector.** It's the interpreter that runs
  *downstream* of YOLO detection. It's what makes occupied phases *meaningful* (determines phase,
  scores interest), but it doesn't find the moments and it doesn't scan whole days (too expensive).
- **How YOLO "counts" (no new model, no retraining):** an object detector already emits one
  bounding box per bird it sees; "count" = tally the boxes above `bird_confidence` (today's code
  only records yes/no). So thresholds stay valid — they decide which boxes count.
- **The count is APPROXIMATE — use it for direction of change, not exact headcount.** Two
  clearly-separated adults → usually 2 boxes (good enough to catch a 1→2 mate-feeding arrival).
  Overlapping birds or **chicks** → unreliable (chicks aren't in training data; occlusion merges
  detections). So we rely on YOLO's count only for "did the number go **up/down**" (a parent
  arrived/left) — more robust than the absolute number — backed by the **outside camera**
  (entrance arrivals/departures) and **motion/audio** spikes.
- **Exact/hard counting goes to Claude Vision:** egg counts, chick counts, "how many are being
  fed," and species ID — done only on the candidate frames YOLO flagged. YOLO finds *that
  something changed*; Claude determines *exactly what and how many*.

### Worked example — why this does NOT return 80% of the day, or make Claude scan thousands of frames

The per-frame scanning is done by **YOLO (free, local), not Claude Vision**. A busy nestling day:

1. YOLO samples ~1 frame/sec × 86,400s = **~86,400 inferences** on the GPU (free; already
   happens today — we just *record the bird count* per frame instead of discarding it).
   Output: a list of 86,400 numbers.
2. We find changes by **arithmetic on that number list** (compare each value to the previous) —
   instant, free, **no pixels/Claude involved**. A busy day ≈ 150–300 parent visits →
   ~300–600 transition points.
3. Each transition → a **SHORT clip (±~8s)**. The long boring stretches *between* transitions
   are **never clipped** — 3 hours of incubation with count stuck at 1 produces *zero*
   transitions. (The old "whole-day blob" came from the old merge-within-35s rule, which
   Milestone 1 replaces.)
4. Result: **~300 clips × ~16s ≈ 80 minutes** of candidate footage from a 24h day, not 19 hours.
5. **Only now** does Claude Vision run — ~6 downscaled frames from each ~16s clip ≈ **~1,800
   images/box/day**. 6 frames across a 16-second window easily shows "landed → fed → left."
   Haiku + Batches + caching → a few dollars.

The change is *located* by free YOLO + arithmetic; Claude Vision only ever *interprets* the tiny
pre-located windows. Main tuning risk: YOLO flicker (1→0→1 false transitions) → debounce
(require the count to hold steady for K frames before counting a transition).

### Claude Vision cost model + gauge

Per-clip cost (6 frames @ ~512px, Haiku 4.5, Batches 50% off, cached system prompt):
~2,000 input + ~150 output tokens ≈ **$0.0015/clip**. Cost is dominated by **candidate count,
which is wildly phase-dependent**:

| Phase | ~clips/box/day | ~$/box/day (Haiku batch) |
|---|---|---|
| Prospecting | ~10 | $0.015 |
| Nest building | ~100 | $0.15 |
| Egg laying | ~20 | $0.03 |
| Incubation | ~40 | $0.06 |
| Hatching | ~60 | $0.09 |
| **Nestlings (peak, uncapped)** | **~300–600** | **~$0.75** |
| Fledging | ~100 | $0.15 |

Uncapped ≈ **$15–20/box/brood**, ~$30–40/box/yr (2 broods). Nestling phase is ~90% of it
(hundreds of near-identical feeding visits).

**Three cost controls (build in):**
1. **Free gauge — measure before spending.** Add `--estimate-cost`: run the (free) YOLO
   detection, count candidates per box/phase, print projected vision cost = `candidates ×
   ~$0.0015` before any API call. Real numbers from real footage; no guessing. Calibrate the
   per-clip token figure once with `messages.count_tokens`.
2. **Cap + dedup the nestling flood.** Cap Claude Vision at ~40 clips/box/day
   (best-by-signal + anomalies); dedup near-identical clips by signal first (visit #87 ≈ #12).
   Cuts nestling ~10× → **~$5–7/box/brood**. This is `max_clips_per_run` made per-box/day
   with smart selection.
3. **Signal-only pre-labeling (YOLO does more).** A clean 1→2→pause→1 count pattern *is* a
   feeding visit — label it from the signal, **no vision call**. Claude Vision is then reserved
   for what only it can do: species ID, quality, egg/chick count, anomalies.

### Detection speed + training automation

**Speed (bottleneck is CPU decode, not GPU — util sits at 3–5%):**
- **Configurable `scan_window`** — a per-site scan window (config; default **00:00–24:00, full
  day, safe**). Restricting to daylight (~06:00–21:00) is an **opt-in** speed lever, NOT a
  default — night is when predation/predator events happen (raccoons, snakes, owls), the highest
  value "drop everything" beats. Because detection reads already-downloaded footage, you can
  **change the window and re-run on existing video**; the catalog's idempotent upsert just *adds*
  the newly-scanned hours' clips (no re-download, no duplicates). Night footage is IR — YOLO may
  fire differently, but the **motion signal** still catches a predator at the entrance regardless
  of species detection.
- **NVDEC hardware decode** — offload decoding to the 3080 Ti's decoder; attacks the real
  bottleneck (biggest single win).
- **Smaller `imgsz`** (640 → 416/320) + larger batch on the 12 GB card.
- **Coarse→fine two-pass** — cheap ~5s scan to find active regions, 1fps only around them.
- Combined target: ~65 min → ~15–25 min/camera. Spec as measurable Milestone 1 options.

**Training relief — YOLO does NOT need to know species.** It is a **single class ("Bird") =
presence only**. Species ID is Claude Vision's job (zero training). So no per-species labeling
is ever required for detection. See the auto-labeling component below for eliminating the manual
per-site FP-negative labeling too.

---

## Code organization (folder structure)

Today `src/` is flat. As the two loops + shared seam grow, reorganize into packages that map
1:1 to the mental model, so a human always knows what does what. **Milestone 1 begins with two
setup steps:** (a) save this plan to a clearly-named committed file **`docs/build_plan.md`**
(the current `.md` filename is a harness scratch name), and (b) the package refactor below (move
existing files, update imports — cheap now, the repo is at initial commit).

```
src/
├── common/            # the shared seam — both loops import these
│   ├── config.py          (was config_loader.py)
│   ├── utils.py
│   └── catalog.py         (NEW — the SQLite interface both loops use)
├── clip_detector/     # LOOP 1 (nightly): download → detect → judge → catalog → phase
│   ├── run.py             (orchestrator; was main.py)
│   ├── nvr_client.py
│   ├── detector.py        (YOLO inference)
│   ├── signals.py         (NEW — count transitions + motion + audio → candidate windows)
│   ├── clip_extractor.py
│   ├── judge.py           (NEW — Claude Vision judging)
│   ├── autolabel.py       (NEW — FP mining → YOLO training data)
│   └── phase_state.py     (NEW — nesting phase/cycle/outcome state machine)
├── video_producer/    # LOOP 2 (triggered): readiness → editorial → render → stage → upload
│   ├── run.py             (orchestrator / CLI)
│   ├── readiness.py       editorial.py   render.py    thumbnail.py
│   ├── staging.py         shorts.py      upload.py    models.py
├── training/          # occasional model training tooling
│   ├── train_model.py     frame_extractor.py
└── digest/            # existing daily-digest stitch+narrate, kept
    ├── clip_stitcher.py   narrator.py
```

- **`common/` is the seam**: `catalog.py` (SQLite) + `config.py` are the only things both loops
  share. Neither loop imports the other.
- Entry points: `python -m src.clip_detector.run` (nightly), `python -m src.video_producer.run`
  (triggered). `.bat` wrappers call these.
- File-path references elsewhere in this plan (e.g. `src/detector.py`, `src/judge.py`) map into
  these packages per the tree above.

## Architecture doc (committed)

Create **`docs/architecture.md`** (committed, human-facing) alongside the existing conceptual
`docs/content_pipeline_design.md`. Split of the two docs:
- `content_pipeline_design.md` — the *conceptual* design (nesting phases, outcomes, generalized
  change model, species). Already exists.
- `docs/architecture.md` — the *code/system* architecture: the folder tree above, the two loops
  and their stages, the three technologies (YOLO / Claude Vision / Claude text) and what each does,
  the catalog as the seam + its table list, the nightly data flow, config surface, and entry
  points. Kept in sync as the build proceeds so the codebase stays understandable later.

## Execution model — one command, config-driven concurrency (NO multiple terminals)

This is already how `main.py` works and is a hard requirement we preserve/extend:

- **One command runs every box.** `python -m src.clip_detector.run` (no args) processes ALL
  configured sites/cameras. It internally spawns its own worker threads — you never open a
  terminal per box. `--site A B C` narrows to a subset; `--date` / `--dry-run` / `--estimate-cost`
  as flags. A `.bat` wrapper is the single Task-Scheduler entry.
- **Concurrency is governed entirely by `config.yaml`**, not by launching processes:
  - Phase 1 download pool: `max_parallel_downloads` (NVR handles ~4 streams).
  - Phase 2 detection pool: `max_parallel_detections` — N cameras detect at once via
    `ThreadPoolExecutor`, each an independent CPU-decode worker.
  - GPU inference serialized across those threads by a shared `model_lock` (one model, no VRAM
    blow-up); CPU decode bounded by `decoder_threads = cpu_count // max_parallel_detections` so it
    never oversubscribes.
  - Phase 2.7 judging batched/parallel too (`judgment.max_clips_per_run`, Batches API).
- **To run more boxes at once you change a number in config**, not the number of terminals. The
  orchestrator scales the pools to whatever's configured. (Design already validated to 4 cameras;
  plan item = validate to full load.)

---

## MILESTONE 1 — Clip Detector (build first)

Lets nightly runs resume on occupied boxes and starts accumulating tagged history.
Everything additive and config-selectable; the verified empty-box presence path
(BirdBox1–4) stays byte-for-byte intact.

### 1. Phase-aware detection — `src/detector.py`  ·  *Tech: YOLO (detector)*
- Add `detect_signals_in_video(...) -> (list[DetectionEvent], list[FrameSignal])` — a
  **copy** of `detect_in_video` (do NOT edit the verified function) that, inside the
  existing single decode loop, also records per sampled frame: `count` (# boxes over
  threshold, including count==0), `max_conf`, and `motion` (mean absdiff of a downscaled
  160×90 gray frame vs previous — trivial cost). New `FrameSignal` dataclass.
- Add `compute_audio_rms(ffmpeg_bin, video_path, interval_sec=1.0) -> dict[int,float]`
  — one extra ffmpeg `astats` pass, gated behind `detection.compute_audio` (default False).
- Add `build_candidate_windows(signals, audio_rms, padding_sec, min_gap_sec, motion_z,
  audio_z) -> list[ClipWindow]`: anchor on **count transitions** (0→1 arrival, 1→2
  mate-feeding, 2→1 departure, 1→0 nest unattended), plus **robust-z (median+MAD)**
  motion/audio spikes at stable count; expand + merge (reuse merge arithmetic).
- Add backward-compatible defaulted fields to `ClipWindow`: `trigger_type` (default
  `"presence"`), `count_start`, `count_end`, `motion_peak`, `audio_peak`.
- `detection_mode` (`auto`|`arrivals`|`activity`, default `auto`, per-site) selects path:
  `arrivals` = existing presence logic (calls the old functions verbatim), `activity` = new
  change-detection (count transitions + motion/audio), `auto` = picks per the box's current
  nesting phase from `phase_state`.

### 2. SQLite catalog — `src/catalog.py` (NEW, stdlib `sqlite3`, no new deps)
- `connect()` sets `WAL` + `foreign_keys`. `init_db()` runs idempotent CREATEs.
- Tables: **clips** (site, camera, date, abs_start_ms, abs_end_ms, duration, trigger_type,
  max_conf, count/motion/audio signals, file_path, posting_state, `UNIQUE(site,camera,abs_start_ms)`
  as idempotency key); **tags** (clip_id, species, behavior, quality_score, notable,
  description, model, `UNIQUE(clip_id,model)`); **cycles** (per box: current_phase,
  phase_entered_date, `outcome` HUMAN-owned default `unknown`, suggested_outcome,
  confidence); **observations** (clip_id, timestamp, controlled-vocab `tag`); **episodes**
  + **episode_clips** (assignment + state). Module constant `OBSERVATION_TAGS`.
- Write/query API: `upsert_clip` (ON CONFLICT upsert → returns clip_id), `update_clip_path`,
  `upsert_tag`, `add_observation`, `get_unjudged_clips(model)`, `clips_for_site_date`,
  `upsert_cycle`. `abs_start_ms = epoch_start_ms + int(window.start_sec*1000)` (same formula
  narrator.py already uses).

### 3. Clip persistence — `src/main.py` + `config_loader.py`
- `PipelineConfig`: add `keep_clips: bool = True`, `clips_library_subdir: str = "clips"`.
- `_finalize_site` cleanup block (main.py:232-238): move keeper clips to
  `output/DATE/SITE/clips/` (durable library) and `catalog.update_clip_path(...)`, then
  `rmtree(raw_dir)` (raw 24h still deleted) and `rmtree(clips_dir)` only after keepers moved.

### 4. Judgment layer — `src/judge.py` (NEW; new Phase 2.7 + standalone CLI)  ·  *Tech: Claude Vision (judge)*
- `judge_clip(...)`: reuse `extract_frames_uniform` for ~6 frames, **downscaled to ~512px**
  → base64 → one anthropic message with multiple image blocks + phase context →
  **tool-use with forced `tool_choice`** (`record_judgment` schema: species, behavior,
  quality_score, notable, description, observations[], suggested_phase) → return validated dict.
- `run_judgment_phase(cfg, conn, date_str, sites)`: iterate `get_unjudged_clips`, per-clip
  try/except, honor `max_clips_per_run`; write tags + observations.
  Idempotent (skips already-judged for that model). **Never writes `cycles.outcome`.**
- **Billing/model:** API pay-per-token (NOT the Max subscription). Default `judgment.model`
  = **Haiku 4.5** (`claude-haiku-4-5`, $1/$5 per 1M) for bulk judging; escalate only
  `notable` clips to Sonnet 4.6 / Opus 4.8. Use the **Batches API** (`messages.batches`,
  50% off, async ≤24h — fits nightly cadence) as the primary path; **prompt-cache** the
  shared phase-context system prompt. Its own config key, separate from the text-only
  narration model. Gate with `judgment.enabled` + `max_clips_per_run`.

### 5. Auto-labeling loop (FP mining) — `src/autolabel.py` (NEW)  ·  *Tech: Claude Vision → YOLO training data*

Eliminates the manual Roboflow false-positive labeling loop by reusing the judgment output.
Scoped tight so it can't become a rabbit hole: it *stages* labels + a summary; a human glances
and approves; retrain uses the existing `train_model.py`.

- Runs right after the judgment pass (has both YOLO's per-frame detections and Claude's verdict
  per clip). For each judged candidate:
  - **YOLO fired + Claude says "no bird"** (shadow/bug/sunlight FP) → write the frame + an
    **empty YOLO label `.txt`** → automatic **negative**. (A negative needs no bounding box —
    the empty file *is* the label. This is the entire current manual pain, now free.)
  - **YOLO fired + Claude confirms "bird"** → keep YOLO's proposed box as a **positive** label.
- Output: YOLO-format image+label pairs into `training/auto_labeled/DATE/SITE/` + a `summary.json`
  (counts, confidences). **No Roboflow round-trip** for the common case; Roboflow stays only for
  optional spot-review.
- Human gate: review the summary, approve, then retrain with `train_model.py` and swap the model
  path in config (existing workflow). Config `autolabel.enabled` (default true), `autolabel.mine_negatives`/`mine_positives`.
- Reuses `frame_extractor` for frame capture and the YOLO boxes already computed in detection.

### 6. Config + `main.py` wiring
**Today (reconfirmed against real `config.yaml`):** sections `nvr`, `claude` (used ONLY by
`narrator.py` for the daily text `.txt` — no vision today), `paths` (`yolo_model` currently
`train9_best.pt`), `detection`, `pipeline`, `sites[]`/`cameras[]`. Every field is read. Config
holds live secrets in plaintext — gitignored, never commit.

**New config — all defaulted so the current file keeps working.** Full commented spec (this
becomes `config.yaml.example`; only new/changed fields shown):

```yaml
claude:
  model: "claude-sonnet-4-6"          # narration TEXT model (existing, daily .txt)
  judgment_model: "claude-haiku-4-5"  # vision JUDGE. options: claude-haiku-4-5 | claude-sonnet-4-6 | claude-opus-4-8
  editorial_model: "claude-opus-4-8"  # story EDITOR (text). options: same as above
  use_batches: true                   # true = Batches API (50% cheaper, async ≤24h) | false = live calls
  daily_cost_cap_usd: 5.00            # halt judging if a run would exceed this. 0 = no cap

catalog:
  db_path: "D:/ClaudeFileServer/VideoSynthApp_Data/catalog.sqlite"   # the SQLite file

detection:
  bird_confidence: 0.55               # global default: min YOLO confidence (0-1) to count a bird PRESENT in a frame.
                                      #   used in BOTH modes: 'arrivals' -> gates clips; 'activity' -> defines present/absent for the count.
                                      #   per-camera 'bird_confidence' (below) overrides this.  (was: confidence_threshold)
  compute_audio: false                # true = also compute audio-loudness signal (one extra ffmpeg pass)
  scan_window:                        # hours of day to scan, 24h clock "HH:MM"
    start: "00:00"                    # default = full day (safe; catches nocturnal predators)
    end:   "24:00"                    # daylight-only speed option: start "06:00", end "21:00"
  activity:                          # clip-sensitivity knobs for 'activity' mode (occupied nests) — separate from bird_confidence
    min_gap_seconds: 20               # merge candidate windows closer together than this
    motion_sensitivity: 3.0           # higher = FEWER motion-spike clips (robust-z threshold)
    audio_sensitivity: 3.0            # higher = FEWER audio-spike clips
    min_stable_frames: 2              # count must hold steady this many samples before a transition counts (debounces YOLO flicker)

judgment:
  enabled: true                       # master switch for the Claude Vision judge
  frames_per_clip: 6                  # frames per clip sent to Claude Vision
  frame_downscale_px: 512             # long-edge px of judged frames (smaller = cheaper)
  max_clips_per_run: 40               # cap per box per day (0 = unlimited); tames nestling-phase cost
  estimate_cost: false                # true = print projected cost and exit (same as --estimate-cost)

autolabel:
  enabled: true                       # mine YOLO training data from Claude verdicts
  mine_negatives: true                # "YOLO fired + Claude says no bird" -> empty-label negative
  mine_positives: true                # "YOLO fired + Claude confirms bird" -> keep YOLO's box as positive

pipeline:
  keep_clips: true                    # true = move keeper clips to output/DATE/SITE/clips/ | false = delete

nvr:
  download_retries: 3                 # retry a failed 1h chunk this many times
  retry_backoff_seconds: 10

sites:
  - name: "BirdBox1"
    output_slug: "BirdBox1"
    enabled: true                     # false = skip this whole site this run
    download: true                    # false = don't pull from NVR; use existing footage (per-site dry-run)
    detection_mode: auto              # auto | arrivals | activity
                                      #   auto     = system picks from the box's current nesting phase (recommended)
                                      #   arrivals = nest empty: any bird showing up = a clip (today's behavior)
                                      #   activity = bird resident: clip only CHANGES (arrivals/departures/feeding/motion/audio)
    species: [bluebird, tree_swallow] # hint for phase-timing + judgment. options: bluebird | tree_swallow | nuthatch | house_wren | unknown
    judgment_enabled: true            # false = detect + catalog but skip Claude Vision (no vision cost)
    scan_window:                      # optional; overrides detection.scan_window for this box
      start: "00:00"
      end:   "24:00"
    stream_stitched: true             # (existing) top/bottom vstack highlight clips
    cameras:
      - id: "6961533c0042e403e400c1c0"
        label: "BirdBox1_inside"
        enabled: true                 # false = skip this camera (e.g. dead cam / SquirrelBox Inside2)
        stream_position: "bottom"     # top | bottom — which half of the stacked inside+outside "stitched highlight"
                                      #   this camera occupies (only used when the site's stream_stitched: true;
                                      #   those ~1920x2160 clips also feed the 9:16 Shorts path)
        bird_confidence: 0.55         # per-camera override of detection.bird_confidence  (was: confidence_threshold)
```

- **Rename `confidence_threshold` → `bird_confidence`** (global `detection.` + per-camera). It is
  NOT mode-exclusive — it defines "bird present in a frame" in both modes. The loader accepts the
  old name `confidence_threshold` as a legacy alias for one release so existing configs don't break.
- New dataclasses `CatalogConfig`, `JudgmentConfig`, `AutolabelConfig`; extend `DetectionConfig`,
  `PipelineConfig`, `SiteConfig`, `CameraConfig`, `ClaudeConfig`, `NVRConfig`, `AppConfig`.
- New CLI flag `--estimate-cost` (runs free YOLO detection, counts candidates, prints projected
  vision cost, exits before any API call).
- `main.py`: connect+init catalog at startup; branch `_detect_and_extract` on effective
  mode; after Phase 2 `upsert_clip` every ExtractedClip; new Phase 2.7 `run_judgment_phase`
  if enabled; finalize updates `file_path` after move. **Strict order:** detect → upsert_clip
  → Phase 2.5 (unchanged) → Phase 2.7 judge → Phase 3 finalize+move.

**Critical files:** `src/detector.py`, `src/catalog.py` (new), `src/judge.py` (new),
`src/autolabel.py` (new), `src/main.py`, `src/config_loader.py`.

---

## MILESTONE 2+ — Video Producer (after the Clip Detector has accrued history)

Sibling package `src/video_producer/` with orchestrator `run.py` (per the folder tree above).
Phased:

- **P0 — catalog interface lock:** freeze clips/phase field names; add `episodes`,
  `producer_runs`, `posting_state`, `episode_id` DDL. Read helpers + dataclasses.
- **P1 — readiness engine (`readiness.py`):** per-box decision from catalog queries —
  `readiness_hit` (≥`min_ready_clips` usable-unused since last episode AND ≥`min_total_seconds`),
  `beat_hit` (`last_beat` in `beat_tags` since last episode), `floor_hit` (≥`weekly_floor_days`
  since last AND some usable material). `--dry-run` prints decisions + writes `producer_runs`.
  Clips reserved (`posting_state`) transactionally; crash-reclaim after N hours.
- **P2 — editorial pass (`editorial.py`)** · *Tech: Claude text/reasoning (editor)* **:** the
  **story brain**. Its system prompt encodes an editorial rubric (arc, tension/payoff, chronology,
  variety, where the box sits in the season); given the candidate clips' metadata + the box's
  history/previous-episode summary, it returns ordered clip_ids + sparse overlays + chapters +
  title/description + continuity `summary`. Metadata-only (the judge already extracted what's in
  each clip) via Claude tool-use. Code guardrails validate clip_ids, cap total duration, enforce
  ≥1 chapter; deterministic fallback on API error (chronological + phase chapters).
- **P3 — render + staging (core):** **drawtext + concat gotcha** — `-c copy` concat can't
  burn text and needs uniform format. Stage 1: re-encode each clip independently to a
  uniform target (1920×1080/30fps/yuv420p/aac48k, `h264_nvenc` default with `libx264`
  fallback, drawtext overlay, `-video_track_timescale 90000` to avoid the documented
  timescale-inflation bug). Stage 2: concat normalized intermediates with `-c copy`
  (reuse `clip_stitcher` pattern). Thumbnail via `extract_frames_uniform` + optional
  Claude pick. Write video + `sidecar.json` to `staging/episodes/<box>/...`; mark clips
  `used`; store episode `summary` for next-week continuity. Music seam = documented
  `amix` insertion point + `music_track` config (default null).
- **P4 — shorts:** daily top-quality clip → 30–60s → 9:16 (Phase 2.5 vstack highlights
  ~1920×2160 are near-vertical, ideal source) → title/desc → `staging/shorts/...`.
- **P5 — upload seam (`src/upload.py`, later):** reuse `yt_broadcast.py` OAuth
  (`SCOPES=[".../auth/youtube"]`, `token.json`) → resumable `videos().insert()` (private) +
  `thumbnails().set()` → sync sidecar/DB `upload_state`. Public auto-publish waits on API audit.
- **P6 — schedule:** `run_producer.bat` + Task Scheduler ~30 min after the harvester.

Sidecar JSON is a shared schema (`content_type`, box, episode_number, title, description,
tags, chapters[{start_sec,timestamp,title}], thumbnail, source_clip_ids, continuity_summary,
upload{state,youtube_video_id}) so manual and future-automated publish share one format.

---

## Verification

**Milestone 1 (end-to-end on one box's existing footage, no NVR needed):**
1. Config BirdBox1 → `detection_mode: activity`, `compute_audio: true`, `judgment.enabled: true`,
   `keep_clips: true`, `catalog.db_path` → scratch file.
2. `python src\main.py --site BirdBox1 --date <existing> --dry-run` (dry-run reuses temp files).
3. Assert: `build_candidate_windows` logs 30–200 windows (not 1); `output/DATE/BirdBox1/clips/*.mp4`
   exists and raw dir removed; `SELECT count(*),trigger_type FROM clips GROUP BY trigger_type`
   shows arrival/departure/motion/audio spread; `tags` has one row/clip for the judgment model;
   `observations` populated.
4. **Idempotency:** re-run same command → clip count unchanged, judged clips keep `judged_at`.
5. **Regression:** run a different box in `detection_mode: arrivals` → clip count identical to a
   pre-change run (proves additive; `arrivals` = today's presence logic verbatim).

**Producer:** `--dry-run` readiness histogram per box before committing thresholds; then a full
episode to `staging/` reviewed manually; ffprobe the first normalized clip to confirm timescale
90000 and uniform params before trusting concat.

## Permissions — `.claude/settings.json` (auto-approve everything except deletes)

Drop this into `.claude/settings.json` at the project root. Everything I expect to use while
building/running/testing is in `allow`; anything that **deletes** is in `ask` so it still prompts
you. (Matchers are listed for both the `PowerShell` tool — your primary shell — and `Bash`;
keep both, harmless if one tool is unused. File-write happens via the `Edit`/`Write` tools.)

```json
{
  "permissions": {
    "allow": [
      "Read", "Edit", "Write", "Glob", "Grep",
      "PowerShell(python:*)", "PowerShell(py:*)", "PowerShell(pip:*)", "PowerShell(pytest:*)",
      "PowerShell(ffmpeg:*)", "PowerShell(ffprobe:*)", "PowerShell(sqlite3:*)", "PowerShell(nvidia-smi:*)",
      "PowerShell(git status:*)", "PowerShell(git diff:*)", "PowerShell(git add:*)", "PowerShell(git commit:*)",
      "PowerShell(git log:*)", "PowerShell(git show:*)", "PowerShell(git branch:*)", "PowerShell(git checkout:*)",
      "PowerShell(git restore:*)", "PowerShell(git stash:*)", "PowerShell(git init:*)", "PowerShell(git config:*)",
      "PowerShell(Get-ChildItem:*)", "PowerShell(Get-Content:*)", "PowerShell(Select-String:*)",
      "PowerShell(Test-Path:*)", "PowerShell(Measure-Object:*)", "PowerShell(Select-Object:*)",
      "PowerShell(Where-Object:*)", "PowerShell(ForEach-Object:*)", "PowerShell(New-Item:*)",
      "PowerShell(Copy-Item:*)", "PowerShell(Move-Item:*)", "PowerShell(where:*)", "PowerShell(Get-Command:*)",
      "Bash(python:*)", "Bash(py:*)", "Bash(pip:*)", "Bash(pytest:*)",
      "Bash(ffmpeg:*)", "Bash(ffprobe:*)", "Bash(sqlite3:*)", "Bash(nvidia-smi:*)",
      "Bash(git status:*)", "Bash(git diff:*)", "Bash(git add:*)", "Bash(git commit:*)",
      "Bash(git log:*)", "Bash(git show:*)", "Bash(git branch:*)", "Bash(git checkout:*)",
      "Bash(git restore:*)", "Bash(git stash:*)", "Bash(git init:*)", "Bash(git config:*)",
      "Bash(ls:*)", "Bash(cat:*)", "Bash(dir:*)", "Bash(where:*)", "Bash(mkdir:*)", "Bash(cp:*)", "Bash(mv:*)"
    ],
    "ask": [
      "PowerShell(Remove-Item:*)", "PowerShell(del:*)", "PowerShell(rd:*)", "PowerShell(rmdir:*)",
      "PowerShell(Clear-Content:*)", "PowerShell(git clean:*)", "PowerShell(git reset --hard:*)",
      "PowerShell(git push --force:*)", "PowerShell(git push --force-with-lease:*)",
      "Bash(rm:*)", "Bash(rmdir:*)", "Bash(git clean:*)", "Bash(git reset --hard:*)",
      "Bash(git push --force:*)", "Bash(git push --force-with-lease:*)"
    ],
    "deny": []
  }
}
```

Notes: (1) `git push` (non-force) is intentionally **not** pre-allowed — pushing is outward-facing,
so it still prompts; add `"PowerShell(git push:*)"`/`"Bash(git push:*)"` to `allow` if you want it
silent. (2) Deletion inside Python (`shutil.rmtree` in the cleanup step) runs *inside* `python` and
can't be gated by a shell matcher — that logic is guarded in code by the `keep_clips`/`cleanup_*`
config flags instead. (3) If you use the `/update-config` skill later, it can edit this file for you.

## Risks
- Motion/audio thresholds are guesses → shipped as config; tune on real occupied footage.
- `detect_signals_in_video` duplicates the verified function → keep shared logic identical, only add signals.
- Vision cost at 20-cam scale → Haiku 4.5 + Batches API (50% off) + prompt caching + 512px frames; gate + `max_clips_per_run`. API pay-per-token, not Max.
- Producer is inert until harvester populates `quality_score`/`behavior`/`phase` → P0 schema lock is critical path.
- drawtext/concat timescale bug recurs if `-video_track_timescale 90000` dropped → single shared encode-params constant + ffprobe check.
- Upload locked to `private` until API audit (weeks) → private insert + manual flip works pre-audit.
- Future music = Content ID risk → seam defaults to royalty-free/licensed only.
