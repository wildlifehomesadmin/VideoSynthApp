# VideoSynthApp - Project Context

## What This Is
An automated daily pipeline that pulls 24 hours of footage from a local UniFi Protect NVR, detects birds/animals using a custom fine-tuned YOLOv11 model, extracts the interesting clips, stitches them into one compiled MP4 per bird/squirrel box site, and generates a Claude-written narration script. Runs every morning via Windows Task Scheduler at 1:00 AM (not yet configured — do this after pipeline is fully verified).

## Current Status (as of 2026-04-15)
- Full pipeline code is written and working end-to-end
- NVR authentication and video download working
- Custom YOLO model v8 trained on 5,604 labeled images (BirdBox1-4 + BirdBox1 false positive negatives), active as of 2026-04-15
- BirdBox1 pipeline verified end-to-end: real bird detections, high confidence (mean 0.92 inside, 0.84 outside)
- **BirdBox1 false positives fixed (v8):** inside bugs/sunlight-circle FPs and outside shadow FPs addressed by adding 1,014 negative frames (54 clips × 20 frames each). v8 metrics: Precision 96.8%, Recall 95.9%, mAP50 97.8%, mAP50-95 89.3% — essentially unchanged from v7, confirming no regression on real bird detection.
- BirdBox2 verified with v3: false positives eliminated (3,998 → 1 inside; 4,748 → 525 outside)
- BirdBox3 verified with v5: clean (73 inside events mean 0.855, 298 outside events mean 0.838)
- BirdBox4 outside verified with v5/v6/v7: clean (2,290-2,302 events mean 0.884-0.895)
- BirdBox4 inside: **fully verified with v7** — 37 clips on 2026-03-30 data, mean conf 0.930, clean diurnal pattern, zero false positives confirmed. Threshold stays at 0.75 (real birds hit 0.75+ consistently; no benefit to lowering).
- BirdBox1-4 configured in config.yaml; SquirrelBox1-4 not yet added
- `--site` flag now accepts multiple slugs: `python src/main.py --site BirdBox3 BirdBox4`
- Task Scheduler has NOT been set up yet — pipeline must be run manually until verified across all sites
- GPU (RTX 3080 Ti) is being used for detection via CUDA PyTorch
- **3-phase parallel pipeline** implemented: download all → detect all → finalize all (Phase 2.5 added for stitched highlights)
- **OpenCV decoder thread fix** implemented to prevent thread oversubscription during parallel detection
- **Stitched highlight extraction** implemented (2026-04-07): Phase 2.5 vstacks already-downloaded inside/outside camera files on-the-fly per detection window. No NAS needed. Set `stream_stitched: true` per site to enable.
- **NVR pre-roll fix** implemented and debugged through multiple iterations (2026-04-07): pre-roll detected via `actual_duration - expected_window_duration`; trimmed using two-stage re-encode + stream-copy with `-video_track_timescale 90000` to prevent timescale mismatch bug. See NVR Pre-Roll section for full detail.
- **ffmpeg concat failure fix** (2026-04-07): `download_video()` now raises `RuntimeError` on concat failure instead of silently continuing with a corrupt/partial file.
- **`keep_chunks: true`** config option added to pipeline section — saves 1h download chunks in `temp/DATE/raw/SITE/chunks_CAMERA/` for inspection instead of deleting them.
- **Pre-roll fix verified** — stitched highlight video timings confirmed correct (2026-04-07). Inside audio added to stitched highlights (`-map 1:a -c:a aac` in `_extract_vstack_highlights`); inside audio preferred over outside (bird calls vs wind noise).

## Project Structure

**Code repo** — `D:\ClaudeProjects\VideoSynthApp\` (GitHub)
```
├── config/
│   ├── config.yaml          # Main config — credentials, paths (gitignored — copy from config.yaml.example)
│   └── config.yaml.example  # Template with placeholders — committed to GitHub
├── src/
│   ├── main.py              # Orchestrator, CLI entrypoint
│   ├── nvr_client.py        # UniFi Protect API client (auth + video download)
│   ├── detector.py          # YOLOv11 detection engine (supports custom + COCO models)
│   ├── clip_extractor.py    # ffmpeg clip cutting
│   ├── clip_stitcher.py     # Cross-camera dedup + ffmpeg concat
│   ├── narrator.py          # Claude API narration script generator
│   ├── config_loader.py     # YAML config loader + dataclasses
│   ├── frame_extractor.py   # Extract still frames from video for training data
│   ├── train_model.py       # Fine-tune YOLO model on custom dataset
│   └── utils.py             # Logging, path helpers
├── linux/
│   ├── stream_record.sh         # (Archived reference) Old NAS-based stitched recording script — superseded
│   └── restream_scripts/        # Live restream Docker scripts running on Linux laptop
│       ├── setup-backyardbox1-split.sh          # BirdBox1 top/bottom vstack → Restreamer (VAAPI)
│       ├── setup-backyardbox1-inside-premium.sh # BirdBox1 inside single-cam → Restreamer
│       ├── setup-backyardbox1-outside-premium.sh# BirdBox1 outside single-cam → Restreamer
│       └── restreamer-watchdog.sh               # Cron watchdog: restarts Restreamer container if down
├── .gitignore
├── CLAUDE.md
├── requirements.txt
└── run_pipeline.bat         # Task Scheduler wrapper (1:00 AM)
```

**Data root** — `D:\ClaudeFileServer\VideoSynthApp_Data\` (not in git)
```
├── output/YYYY-MM-DD/       # Final MP4 + .txt per site per day
│   └── SITE/
│       ├── SITE_YYYY-MM-DD.mp4  # Daily compiled digest
│       ├── SITE_YYYY-MM-DD.txt  # Claude narration script
│       └── stitched_highlights/ # On-the-fly vstack clips (when stream_stitched: true)
├── temp/YYYY-MM-DD/         # Working files (raw downloads + clips)
├── logs/                    # Daily log files
├── models/
│   ├── train8_best.pt       # Active custom YOLO model (v8) ← ACTIVE
│   ├── train7_best.pt       # Previous model (v7) — kept as backup
│   └── yolo11n.pt           # Base COCO model (auto-downloaded on first run)
├── runs/train/              # v8 training artifacts (weights, metrics plots)
├── runs/detect/training/runs/   # v1-v7 training artifacts
└── training/
    ├── frames*/                  # Extracted frames (pre-labeling)
    ├── frames_fp_birdbox1/       # 1,014 BirdBox1 false positive frames (v8 negatives)
    ├── roboflow_export*/         # Roboflow labeled dataset exports
    ├── roboflow_export_v8/       # v8 full project export (5,604 images, train-only split)
    ├── dataset_v7/               # Backup of v7 dataset (4,590 images, 80/20 split)
    └── dataset/                  # Active dataset (v8)
        ├── images/train/    # 80% of labeled images (4,483 images)
        ├── images/val/      # 20% of labeled images (1,121 images)
        ├── labels/train/    # YOLO format .txt annotation files
        ├── labels/val/
        └── data.yaml        # Dataset config (1 class: Bird)
```

## Code layout (2026 refactor)
`src/` is organized into packages that map to the two pipeline loops (see
[docs/architecture.md](docs/architecture.md) for the full map, and
[docs/build_plan.md](docs/build_plan.md) for the build plan):
- `src/common/` — `config.py` (was config_loader.py), `utils.py`, `catalog.py` (SQLite seam)
- `src/clip_detector/` — nightly loop: `run.py` (was main.py), `nvr_client.py`, `detector.py`,
  `signals.py`, `clip_extractor.py`, `judge.py` (Claude Vision), `autolabel.py`, `phase_state.py`
- `src/video_producer/` — triggered loop (Milestone 2, not built yet)
- `src/training/` — `train_model.py`, `frame_extractor.py`
- `src/digest/` — existing daily-digest `clip_stitcher.py`, `narrator.py`

## How to Run
```powershell
# Activate venv
.venv\Scripts\activate

# Run full pipeline for all enabled sites (defaults to yesterday's footage)
python -m src.clip_detector.run

# Run for one site only
python -m src.clip_detector.run --site BirdBox1

# Process a specific date
python -m src.clip_detector.run --date 2026-03-24

# List all cameras on the NVR
python -m src.clip_detector.run --list-cameras

# Run without re-downloading (use existing temp files)
python -m src.clip_detector.run --site BirdBox1 --dry-run

# Estimate Claude Vision cost from a free detection pass, then exit
python -m src.clip_detector.run --site BirdBox1 --date 2026-03-24 --dry-run --estimate-cost
```

### Training Workflow
```powershell
# Extract frames from detection clips — fixed interval (good for clips of known length)
python -m src.training.frame_extractor --source temp/2026-03-24/clips/BirdBox1/BirdBox1_inside --output training/frames --interval 30 --max-frames 300

# Extract frames evenly distributed across each clip's full duration (recommended for FP clips of varying length)
# --frames-per-clip N guarantees exactly N frames spread start-to-finish regardless of clip length
python -m src.training.frame_extractor --source "D:/False positives" --output "D:/ClaudeFileServer/VideoSynthApp_Data/training/frames_fp_birdbox1" --frames-per-clip 20

# NOTE: the Clip Detector now auto-mines training data (empty-label negatives from
# "YOLO fired + Claude says no bird") into training/auto_labeled/DATE/SITE/ — review
# summary.json, then merge + retrain. This largely replaces the manual Roboflow FP loop.

# Train/retrain model after labeling in Roboflow and exporting YOLOv11 format
# Note: --model and --project must be absolute paths since models/ and runs/ are in the data root
python -m src.training.train_model `
  --data "D:/ClaudeFileServer/VideoSynthApp_Data/training/dataset/data.yaml" `
  --model "D:/ClaudeFileServer/VideoSynthApp_Data/models/yolo11n.pt" `
  --project "D:/ClaudeFileServer/VideoSynthApp_Data/runs" `
  --epochs 100 --batch 16
```

## Camera Sites Configured
BirdBox1-4 are configured in config.yaml. SquirrelBox1-4 not yet added. Full camera list from NVR:

| Camera Name | ID |
|---|---|
| G5 Flex - BirdBox1 Inside | 6961533c0042e403e400c1c0 |
| G5 Flex - BirdBox1 Outside | 697c4c280024bd03e406e127 |
| G5 Flex - BirdBox2 Inside | 6976857c001ebd03e4012c51 |
| G5 Flex - BirdBox2 Outside | 697c4f700049bd03e406e81c |
| G5 Flex - BirdBox3 Inside | 69af1b44001a5c03e41c7e59 |
| G5 Flex - BirdBox3 Outside | 698bdea40011bd03e4194e9d |
| G5 Flex - BirdBox4 Inside | 69af538400175c03e41cc881 |
| G5 Flex - BirdBox4 Outside | 69b21b1400195c03e4206b34 |
| G5 Flex - SquirrelBox1 Inside | 69b05914001e5c03e41df2d1 |
| G5 Flex - SquirrelBox1 Inside2 | 69b1c0d800215c03e41fd8bc |
| G5 Flex - SquirrelBox1 Outside | 69b30f4c00145c03e421e6be |
| G5 Flex - SquirrelBox2 Inside | 69b06f9400425c03e41e1204 |
| G5 Flex - SquirrelBox2 Inside2 | 69b1cc54001a5c03e41fead5 |
| G5 Flex - SquirrelBox2 Outside | 69b326f8003a5c03e42215bd |
| G5 Flex - SquirrelBox3 Inside | 69b08dd0001e5c03e41e417c |
| G5 Flex - SquirrelBox3 Inside2 | 69b1df8c001c5c03e420089c |
| G5 Flex - SquirrelBox3 Outside | 69b334cc00195c03e4222e47 |
| G5 Flex - SquirrelBox4 Inside | 69b0a6a800275c03e41e675e |
| G5 Flex - SquirrelBox4 Inside2 | 69b3017800335c03e421cbae |
| G5 Flex - SquirrelBox4 Outside | 69b33ea4002b5c03e42240b7 |

## Key Technical Decisions & Discoveries

### UniFi Protect API (Critical)
- NVR IP: 192.168.3.165, Protect version 6.2.88
- **Two separate APIs exist:**
  - Integration API v1 (`/proxy/protect/integration/v1/`) — uses `X-API-KEY` header, works for camera list only
  - Legacy API (`/proxy/protect/api/`) — uses cookie auth (TOKEN + X-Csrf-Token header), needed for video download
- **Video export endpoint:** `GET /proxy/protect/api/video/export?camera={id}&start={epoch_ms}&end={epoch_ms}`
  - NOT `/proxy/protect/api/cameras/{id}/video` (that path doesn't exist in v6)
- **24h exports time out** — the NVR takes too long to prepare large exports. Solution: download in 1-hour windows and concatenate with ffmpeg. Each 1h window starts streaming within ~15 seconds.
- **Login rate limiting:** The NVR aggressively rate-limits `/api/auth/login` (429). The code pre-authenticates once via `warm_session()` before spawning parallel download threads. Never call login from multiple threads simultaneously.
- **CSRF token:** The login response returns `X-Csrf-Token` header — this must be sent with every subsequent request to the legacy API.
- **NVR login credentials:** username `videoextract` in UniFi OS. The `videoextract` user must have Viewer access in the UniFi Protect app (not just UniFi OS).

### Download Behavior
- Downloads a full calendar day of footage (midnight-to-midnight local time), NOT a rolling 24h window
- Default date is **yesterday** when no `--date` is specified
- Downloads in 1-hour chunks to avoid NVR timeout, then concatenates with ffmpeg
- `skip_download_if_exists: true` — skips re-downloading if raw file already exists in temp/
- `keep_chunks: true` — saves trimmed 1h chunks in `temp/DATE/raw/SITE/chunks_CAMERA/` for inspection (default false)

### NVR Pre-Roll Issue and Fix (Critical for Timestamp Accuracy)
The NVR's video export endpoint starts exports at the nearest keyframe **before** the requested start time. Each 1-hour chunk therefore begins 1-5s early (the "pre-roll"). Since inside and outside cameras have different keyframe intervals (inside ~1s, outside ~5s), the accumulated pre-roll across 24 chunks is different per camera:
- Inside: ~25s total extra duration (86,425s vs 86,400s)
- Outside: ~68s total extra duration (86,468s vs 86,400s)

This caused **growing drift** in stitched clips: 13s offset at 7am, 33s at 7pm (the gap grows ~2s/hour because outside accumulates ~3s more pre-roll per chunk than inside).

**Fix in `nvr_client.py`:** After each chunk downloads, `_get_chunk_preroll_sec()` detects pre-roll by comparing actual chunk duration (from ffprobe) against the expected window duration (e.g., 3600s). `pre-roll = actual_duration - expected_duration`. Then `_trim_chunk_preroll()` removes it using a two-stage approach:
1. Re-encode only the short pre-roll gap (1-5s) at `ultrafast` preset with `-video_track_timescale 90000` for frame-accurate cut
2. Stream-copy everything from the first clean keyframe onward (fast)
3. Concatenate both parts with ffmpeg concat demuxer

This is frame-accurate (sub-second) because re-encoding allows cutting at any frame, not just keyframe boundaries. Without re-encoding, `-c copy` could only cut at keyframe boundaries.

**Why duration-based detection (not timestamps):** The `creation_time` metadata tag in NVR exports is set to the export/download time, not the recording start time. The `format.start_time` PTS is 0-based (not epoch), so it provides no recording timestamp either. Duration comparison is the only reliable method.

**Critical: `-video_track_timescale 90000` on Part 1 re-encode (bug discovered 2026-04-07):**
The NVR's H.264 stream uses a 90000 Hz timescale (standard MPEG). When Part 1 is re-encoded with libx264, ffmpeg defaults to writing the MP4 container with timescale 1/15360. Part 2 (stream-copied) retains the original 1/90000 timescale. When both parts are concatenated with `-c copy`, the concat demuxer interprets Part 2's raw PTS ticks using Part 1's timescale (1/15360), inflating reported video duration by 90000/15360 ≈ 5.86× (3600s → ~21,093s, i.e. "5 hours 51 minutes"). Audio is unaffected (AAC uses a separate timescale). Fix: pass `-video_track_timescale 90000` to the Part 1 re-encode so both parts use the same container timescale before concatenation.

**Existing downloaded files** have the accumulated drift. Re-download to get corrected files.

### ffmpeg Location
Installed via winget (`winget install Gyan.FFmpeg`), located at:
```
C:\Users\psagu\AppData\Local\Microsoft\WinGet\Packages\Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe\ffmpeg-8.1-full_build\bin\ffmpeg.exe
```
This path is set in config.yaml under `paths.ffmpeg_bin`.

### YOLO Detection — Custom Fine-Tuned Model
- **Active model:** `D:/ClaudeFileServer/VideoSynthApp_Data/models/train8_best.pt` (v8, trained on BirdBox1-4 + BirdBox1 FP negatives)
- **Training data:** 5,604 labeled images — BirdBox1 (positives + 1,014 new FP negatives), BirdBox2-4 (negatives + some positives), labeled in Roboflow
- **Model class:** 1 class — `Bird` (class ID 0). NOT using COCO class IDs anymore.
- **Performance (v8):** Precision 96.8%, Recall 95.9%, mAP50 97.8%, mAP50-95 89.3%
- **Per-camera confidence thresholds (current):**
  - BirdBox1 inside: 0.35, BirdBox1 outside: 0.55
  - BirdBox2 inside: 0.35, BirdBox2 outside: 0.55
  - BirdBox3 inside: 0.35, BirdBox3 outside: 0.55
  - BirdBox4 inside: **0.75** (intentionally elevated — real birds hit 0.75+ consistently, mean 0.930; no benefit to lowering)
  - BirdBox4 outside: 0.55
- **Detection CSVs** saved per camera (e.g., `BirdBox1_inside_detections.csv`) with timestamp, class, confidence per event — useful for threshold tuning and false positive analysis
- `frame_sample_interval: 30` = ~1fps effective on 30fps video
- `clip_padding_seconds: 6` — extra context before/after detection window
- `iou_merge_threshold_seconds: 35` — merge detection windows within 35 seconds (reduced from 60 to tighten clips)
- Detection takes ~65 min per 24h camera on RTX 3080 Ti with CUDA (single camera, uncontested)
- With decoder_threads=2 (parallel mode), each camera takes ~80-100 min but many run simultaneously

### Custom Model Training History
- **v1 (train/):** 1,155 images, inside cameras only. Great inside accuracy but massive false positives on outside cameras.
- **v2 (train2/):** 2,281 images, added BirdBox1 outside. Fixed BirdBox1 outside false positives.
- **v3 (train3/):** 2,826 images, added 545 BirdBox2 negatives. Fixed BirdBox2: inside 3,998→1, outside 4,748→525 (mean conf 0.81).
- **v4 (train4/):** 4,498 images, added BirdBox3 (335 frames) + BirdBox4 (1,337 frames, mix of negatives and some positives). BirdBox3 clean; BirdBox4 outside had ambiguous small-bird labels causing false positives.
- **v5 (train5/):** 4,498 images (same), BirdBox4 outside labels cleaned in Roboflow (removed ambiguous small-bird annotations). BirdBox4 outside fixed (2,302 events mean 0.895). BirdBox4 inside still elevated — lacks confirmed positive bird examples, threshold raised to 0.75 as workaround.
- **v6 (train6/):** 4,551 images, added 53 new BirdBox4 inside negative frames from 3 specific false-positive clips (30622.5s, 31047.5s, 36146.6s). Those 3 clips eliminated. Mean conf 0.929. Precision 96.7%, Recall 96.5%, mAP50 98.3%.
- **v7 (train7/):** 4,590 images, added 39 more BirdBox4 inside negative frames (clips 35742.6s, 36416.6s, 38720.7s) + corrected 667 existing BirdBox4 inside annotations in Roboflow (some empty boxes had been incorrectly labeled as birds). Precision 97.0%, Recall 97.6%, mAP50 98.4%, mAP50-95 89.5%. Validated 2026-04-02: BirdBox4 inside 37 clips mean 0.930, outside 41 clips mean 0.895, all 6 targeted FP clips eliminated, clean diurnal pattern confirmed.
- **v8 (runs/train/):** 5,604 images, added 1,014 BirdBox1 false positive frames as negatives (19 inside clips: bugs crawling inside box + circular sunlight spot through entry hole; 35 outside clips: shadow from adjacent camera cast on box exterior). Frames extracted at 20 evenly-distributed frames per clip using new `--frames-per-clip` option. Precision 96.8%, Recall 95.9%, mAP50 97.8%, mAP50-95 89.3%. No regression on real bird detection. Trained 2026-04-15. ← ACTIVE
- All models trained for 100 epochs, batch 16, imgsz 640 on RTX 3080 Ti (~20-35 min per training run)
- Roboflow used for labeling. Export as YOLOv11 format (exports to `train/images/` and `train/labels/`), then split 80/20 locally.
- **Important:** Roboflow full-project export includes ALL images (old + new). When merging for existing sites with corrected annotations, overwrite ALL labels for that site (not just new images) — corrected annotations must replace old ones in the dataset.
- **Label quality lesson (v4→v5):** Labeling small/barely-visible birds as positives causes high-confidence false positives — the model learns subtle low-contrast features and fires on similar-looking backgrounds. Only label birds that are clearly and unambiguously visible. When uncertain, leave blank.
- **Label correction lesson (v6→v7):** If high-confidence false positives persist after adding negatives, check whether existing positive annotations on that camera are incorrect (e.g., empty nest boxes labeled as having birds). Fixing incorrect positive labels is as important as adding negatives.

### Stitching Logic (clip_stitcher.py)
- Clips from all cameras for a site are pooled and sorted by absolute wall-clock time
- Cross-camera deduplication: if inside and outside clips overlap >50% in time, keep the one with higher confidence
- Surviving clips are concatenated with ffmpeg `-c copy` (no re-encoding)
- Final video interleaves inside/outside views chronologically

### GPU Setup
- NVIDIA RTX 3080 Ti (12GB VRAM)
- CUDA PyTorch installed: `pip install torch --index-url https://download.pytorch.org/whl/cu121`
- `nvidia-smi` shows ~3-5% GPU-Util during detection — this is normal. YOLOv11n is tiny (~20-50ms per batch inference), and the bottleneck is CPU frame decoding, not GPU. The GPU bursts briefly then waits.
- `detector.py` explicitly calls `model.to(device)` after loading — ultralytics doesn't always auto-detect CUDA
- Training uses ~2.2GB VRAM

### Pipeline Architecture (3-Phase Parallel)
`main.py` runs three sequential phases with internal parallelism:

**Phase 1 — Global Download:** All cameras from all sites download simultaneously via `ThreadPoolExecutor(max_workers=max_parallel_downloads)`. NVR handles 4 concurrent streams fine (`max_parallel_downloads: 4`).

**Phase 2 — Global Detection:** All downloaded cameras run detection in parallel via `ThreadPoolExecutor(max_workers=max_parallel_detections)`. A shared `model_lock` serializes GPU inference calls across threads. Each thread does CPU-bound frame decoding (OpenCV) independently.

**Phase 2.5 — Stitched Highlights (optional):** For sites with `stream_stitched: true`, pools all detection events from both cameras, merges into unified windows, then runs ffmpeg vstack on the already-downloaded files per window. Sequential per site, fast.

**Phase 3 — Per-site Finalize:** Sequential stitch + narrate for each site. Takes seconds.

### OpenCV Decoder Thread Oversubscription (Critical)
OpenCV's ffmpeg backend defaults to ~16 internal threads per `VideoCapture` for H.264 decoding. With N parallel detections, that creates N × 16 threads, overwhelming the CPU scheduler.

**Fix (in `detector.py`):** Pass `[cv2.CAP_PROP_N_THREADS, decoder_threads]` as params to `cv2.VideoCapture()`. `main.py` calculates `decoder_threads = max(1, cpu_count // max_parallel_detections)` and passes it through `_detect_and_extract()` → `detect_in_video()`.

**Important:** `cv2.setNumThreads()` does NOT control ffmpeg decoder threads — it only affects OpenCV's parallel_for_ operations. Must use `CAP_PROP_N_THREADS` via the VideoCapture constructor params.

**Benchmarks (4 cameras on 2026-03-26 data, Ryzen 9 5900X 12c/24t):**

| Config | Process Threads | CPU Usage | Time per 2% | Projected Total |
|---|---|---|---|---|
| No fix (16 decoder threads/capture) | 108 | 97% | 2m 33s | ~122 min |
| decoder_threads=6 | 72 | 96% | 2m 38s | ~125 min |
| decoder_threads=2 | 53 | 56% | 3m 18s | ~158 min |

- decoder_threads=6 barely helped (still oversubscribed at 72 threads on 24 cores)
- decoder_threads=2 is ~30% slower per camera but uses only 56% CPU, leaving headroom for 12+ parallel cameras
- For 12 parallel detections: decoder_threads=2 → 12×2=24 decode threads, perfect fit for 24 logical CPUs

### Per-Site False Positive Pattern (Critical for New Sites)
Each box has a unique visual environment. The model will produce false positives on any site whose images weren't in the training data. This has been confirmed with BirdBox1 (v1→v2) and BirdBox2 (v2→v3).

**Signs of false positives:** Mean confidence ~0.50-0.65, many events below 0.50, hundreds or thousands of total events for a 24h window.

**Fix:** Add negative examples from that site's false-positive clips to the training dataset, retrain. Negative examples (blank labels) teach the model what that box's background looks like without an animal.

**BirdBox2 before/after (2026-03-26 data, v2 → v3):**

| Camera | v2 Events | v3 Events | v2 Mean Conf | v3 Mean Conf | v2 Below 0.50 | v3 Below 0.50 |
|---|---|---|---|---|---|---|
| BirdBox2_inside | 3,998 | **1** | 0.51 | **0.91** | 59.8% | 0% |
| BirdBox2_outside | 4,748 | **525** | 0.64 | **0.81** | ~30% | 0% |

**Retraining workflow for a new site:**
1. Add site to config.yaml, run pipeline once
2. Check detection CSVs — if mean conf <0.70 or thousands of events, it's false positives
3. Extract frames: `python src/frame_extractor.py --source temp/DATE/clips/SITE/CAMERA --output training/frames_SITE --frames-per-clip 20`
   (Use `--frames-per-clip 20` rather than `--interval`/`--max-frames` — clips vary in length and this guarantees even temporal coverage from each one)
4. Upload to Roboflow, leave blank (or box real animals), export as YOLOv11 format
5. Roboflow exports full project to `train/images/` and `train/labels/`. Filter by site name to add only new images to dataset (80/20 split), avoid duplicating existing entries.
6. Retrain: `python src/train_model.py --data training/dataset/data.yaml --epochs 100 --batch 16`
7. Update `config.yaml` yolo_model path to new trainN/weights/best.pt
8. Delete old clips, re-run pipeline, compare confidence CSVs

**Efficiency tip:** Add ALL new sites to config.yaml and run once, then extract frames and label all sites in one Roboflow session before retraining — one retrain covers all new sites.

**Known BirdBox1 false positive patterns (addressed in v8):**
- *Inside:* Bugs crawling inside the box trigger detections. Circular spot of sunlight shining through the entry hole also fires.
- *Outside:* Shadow from an adjacent camera casting onto the box exterior triggers detections.
- Fix: 54 FP clips (19 inside, 35 outside) → 1,014 negative frames added in v8.

### Stitched Highlight Extraction (Phase 2.5) (2026-04-07)

Phase 2.5 produces top/bottom stitched highlight clips for social media / YouTube, showing both inside and outside camera views simultaneously for each detection window.

**Architecture (current — no NAS needed):**
```
Windows PC only
───────────────
Phase 1: download BirdBox1_inside.mp4 + BirdBox1_outside.mp4 from NVR → temp/
Phase 2: detect on both files → unified detection events (both cameras pooled)
Phase 2.5: for each detection window, ffmpeg vstack both files at same seek position → stitched_highlights/
Phase 3: stitch daily digest as usual
```

**How it works:**
- Detection events from both cameras are pooled and merged into unified clip windows
- Both camera files are seeked to the same `start_sec` simultaneously via ffmpeg vstack filter
- Output: 1080×1080 (each half 1920×540) libx264 clip per window in `output/DATE/SITE/stitched_highlights/`
- Audio: inside camera audio is used (`-map 1:a`); inside picks up bird calls directly, outside is mostly wind noise
- No NAS, no intermediate stitched file, no Linux laptop involvement

**Config fields:**
- Per-site: `stream_stitched: true/false` — enables Phase 2.5 for that site (default false)
- Per-camera: `stream_position: top/bottom` — which camera goes on top in the vstack

**Live restream is separate:**
The Linux laptop runs Docker containers (`linux/restream_scripts/`) that pull RTSP streams from the NVR and push to Restreamer → YouTube using VAAPI hardware encoding. This is completely independent of the highlight extraction pipeline. The Docker containers use `--restart always` for resilience. VAAPI is important for the live stream because up to 8 simultaneous stitched streams would overwhelm CPU with software encoding; VAAPI offloads to Intel Quick Sync.

**RTSP tokens for live restream (BirdBox1):**
- Inside: `rtsp://192.168.3.165:7447/jFEAbJYwOKWciRlT`
- Outside: `rtsp://192.168.3.165:7447/tOxsFHmExNA4dNez`
- Split (both): inside=`rS7T2Y2e3QJHGKQ5`, outside=`oQCIofxsvkayUQgE`
- Restreamer RTMP for split stream: `rtmp://192.168.3.50/13d672a5-14d3-4865-a02d-d27f42f2896b.stream`

**To activate stitched highlights for a site:**
Set `stream_stitched: true` in config.yaml for that site. No other setup needed — uses already-downloaded files from Phase 1.

### YouTube Live Scheduling (Direct-to-YouTube, cron-driven) (2026-06-16)

The live YouTube stream for BirdBox1 inside was moved **off Restreamer** (which was unstable) to **direct RTSP→YouTube** via an FFmpeg/VAAPI Docker container. It now starts/stops on a daily schedule via cron. This replaces the old `yt_rotator.py` approach.

**Two independent layers (the source of much past confusion):**
- **Ingest** — the FFmpeg Docker container pushing bytes to a YouTube *stream key*. Started/stopped by `docker run`/`docker stop`.
- **Broadcast** — the YouTube *liveBroadcast* object (the public watch page). Created via the YouTube Data API.

**Critical fact — YouTube deprecated "default broadcasts" on 2020-09-01.** A reusable stream key no longer perpetually auto-creates/ends a broadcast when you push to it. Every go-live needs a broadcast object created *per event* (API `liveBroadcasts.insert` + `bind`). Auto-start/auto-stop still exist but are now **per-broadcast properties** (`enableAutoStart`/`enableAutoStop`), which is why the toggles only appear on scheduled streams in YouTube Studio, never on the bare key. See: developers.google.com/youtube/v3/live/guides/migration-guide-default-broadcasts

**Current architecture (Architecture A + minimal API, single-source multi-box):**
```
Morning (cron, ONE token):  golive.sh <box>
   = yt_broadcast.py --start --box <box>   (create broadcast w/ enableAutoStart+enableAutoStop=True, bind to box's key)
   && stream-box.sh <box>                  (FFmpeg encoder → YouTube AUTO-STARTS the bound broadcast)
Night (cron, ONE token):    endlive.sh <box>
   = docker stop yt-<box>                   (stop ingest first)
   && yt_broadcast.py --stop --box <box>    (transition the broadcast to 'complete' — deterministic)
```

**Single source of truth = `linux/boxes.json`.** Each box is one entry keyed by its name (e.g. `bb1-inside`) holding `stream_id` + `rtsp` + `title` (+ optional `scale`/`vbitrate`/`maxrate`/`bufsize`/`privacy`/`description`, defaults applied). From the box name, everything else is **derived**, not re-typed:
- container name = `yt-<box>`
- per-box state file = `current_broadcast_<box>.json` (so boxes never collide — see below)
- **rtmp ingest key is looked up from `stream_id` via the API** (`--env`), so the encoder never hardcodes the key and it can't drift out of sync with what the broadcast binds to (this eliminates the old #1 footgun).
Adding a box = add one `boxes.json` entry + two cron lines referencing the name. Nothing else.

**Stitched (top/bottom) streams** are just `"type": "split"` in the box entry, with `rtsp_top` + `rtsp_bottom` (instead of `rtsp`), a per-input `scale` like `1280:720`, and optional `sync_offset_frames` (default 30 = 1s @30fps, the cross-camera latency fix). Only the encoder branches: `stream-box.sh` reads `TYPE` from `--env` and builds either the single-input command or the two-input `vstack` command. The broadcast/identity layer (`--start`/`--stop`/`golive`/`endlive`/container name/state file) is identical for both types. `-re` on both inputs is required for vstack sync.

**Why per-box state files (real bug, 2026-06-21):** previously two copies of the script in one dir shared a single `current_broadcast.json`, so box1's `--stop` read box2's last-written broadcast ID and ended box2. One script + `--box` + `current_broadcast_<box>.json` is the fix. (`--stop` ends only the one ID in that box's state file, never "all".)

**YouTube's auto-stop is unreliable** — it parks the broadcast in a "reconnecting" state instead of ending it when ingest drops. So `endlive.sh` ends it explicitly via `--stop`. `enableAutoStop=True` is kept only as a fallback. Explicit `--stop` is safe (unlike the old yt_rotator) because ingest is stopped FIRST — no lingering RTMP feed to spawn a replacement broadcast.

**Files (`linux/`):**
- `boxes.json` — the single config. Edit this, not the code.
- `yt_broadcast.py` — multi-box broadcast manager. Commands: `--auth`, `--list-streams`, `--list-boxes`, `--start/--stop/--status/--env --box <name>`. Logs to stderr so `--env` stdout is eval-clean. Replaces `yt_rotator.py`.
- `restream_scripts/stream-box.sh <box>` — generic encoder (`docker run` named `yt-<box>`, `--restart unless-stopped`); pulls all settings from `yt_broadcast.py --env`.
- `restream_scripts/golive.sh <box>` / `endlive.sh <box>` — cron wrappers (the only things cron calls).
- `yt_rotator.py` — reference only; **do not schedule it** (its auto-flags-OFF + continuous-ingest model caused duplicate broadcasts ~12h apart).
- `restream_scripts/setup-backyardbox1-inside-premium-1080p-youtube-scheduled.sh` — superseded by `stream-box.sh`; kept for reference.

**Key correctness requirements:**
- Keep the daily on-window **≤12h** to stay under YouTube's max broadcast length (avoids mid-stream rollover).
- `--restart unless-stopped` (NOT `always`): a host reboot during the off-window must not relaunch the encoder off-schedule; continuous ingest with no bound broadcast is what spawns rogue broadcasts.
- The `restreamer-watchdog.sh` cron only restarts the `restreamer` container, so it does NOT fight the scheduled `docker stop` of the FFmpeg streamers.

**Deployment on the Linux server:** `yt_broadcast.py` + `boxes.json` + `token.json` + `client_secrets.json` in `~/yt-rotator/`, run via `~/yt-rotator/venv/bin/python`; the `*.sh` wrappers wherever you keep them (set `YT_PY`/`YT_APP` env vars if paths differ from the defaults baked into the scripts). Only BirdBox1 inside is direct-to-YouTube so far; the other `restream_scripts/` still target Restreamer (`192.168.3.50`).

### Download Performance
- NVR supports 4 concurrent video export streams (tested, works fine)
- 4 cameras × 24h footage downloads in ~48 min parallel
- Inside cameras: ~19-20 GB per 24h
- Outside cameras: ~36-39 GB per 24h (higher bitrate due to more visual complexity)

### Claude API
- Used ONLY for narration script generation in `narrator.py`
- NOT used for detection, training, or any other pipeline step
- Model: claude-sonnet-4-6, max_tokens: 2048

### Python Environment
- Python 3.10.6 (use `py` launcher, not `python`)
- venv at `.venv\`, activate with `.venv\Scripts\activate`
- Dependencies: anthropic, ultralytics, opencv-python, requests, PyYAML
- CUDA PyTorch: `pip install torch --index-url https://download.pytorch.org/whl/cu121`

## Next Steps (TODO)
1. **Add SquirrelBox1-4 to config.yaml** — camera IDs are in the table above. Expect false positives on first run; follow per-site retraining workflow. Each squirrel box has two inside cameras (Inside + Inside2) plus one outside.
2. **Add squirrel/deer/turkey/elk classes** when footage is available — label in Roboflow, update data.yaml nc/names, retrain
3. **Configure Windows Task Scheduler** once all sites are verified end-to-end
4. **Archival strategy** — decide where to store raw 24h files long-term (Windows PC, NAS, or elsewhere). All outputs (raw, clips, stitched highlights, narration) currently stay in temp/ and output/ on Windows.
5. **Optional:** Validate parallel detection scaling at full 20-camera load (currently tested up to 4 cameras in parallel)

## Configuring Task Scheduler (when ready)
```powershell
schtasks /create /tn "VideoSynthApp" /tr "D:\ClaudeProjects\VideoSynthApp\run_pipeline.bat" /sc daily /st 01:00 /ru SYSTEM
```
Or use Task Scheduler GUI: search "Task Scheduler" in Start, create Basic Task, daily at 1:00 AM, action = start `run_pipeline.bat`, "Start in" = `D:\ClaudeProjects\VideoSynthApp`.
