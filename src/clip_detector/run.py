"""
VideoSynthApp pipeline orchestrator.

Usage:
  python src/main.py [options]

Options:
  --config PATH        Path to config.yaml (default: config/config.yaml)
  --date YYYY-MM-DD    Process footage for this date (default: today)
  --site SLUG [SLUG …] Run only these sites (accepts multiple slugs)
  --list-cameras       Print camera list from NVR and exit
  --dry-run            Skip downloads; use existing temp files only
  --download-only      Download footage then exit (skip detection, stitching, narration)
"""

from __future__ import annotations

import argparse
import logging
import os
import shutil
import subprocess
import sys
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace as _replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

# Allow running as `python src/clip_detector/run.py` from project root (in addition to -m)
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.clip_detector.clip_extractor import ExtractedClip, extract_all_clips
from src.digest.clip_stitcher import stitch_site_video
from src.common.config import AppConfig, CameraConfig, SiteConfig, load_config
from src.clip_detector.detector import (
    ClipWindow, DetectionEvent, FrameSignal, compute_audio_rms, detect_in_video,
    detect_signals_in_video, load_model, merge_detection_windows, save_events_csv,
)
from src.clip_detector.signals import build_candidate_windows
from src.digest.narrator import generate_site_narration, save_script
from src.clip_detector.nvr_client import download_video, get_camera_list, warm_session
from src.common.utils import ensure_dir, date_epoch_ms_range, format_duration, setup_logging
from src.common import catalog
from src.clip_detector import judge, autolabel, phase_state

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Stitched highlight helpers (Phase 2.5)
# ---------------------------------------------------------------------------

def _extract_vstack_highlights(
    ffmpeg_bin: str,
    site_slug: str,
    top_path: Path,
    bot_path: Path,
    windows: list[ClipWindow],
    output_dir: Path,
) -> int:
    """
    For each detection window, cut a clip from both camera files simultaneously
    and vstack them (top/bottom) into a single highlight clip.
    No intermediate stitched file needed — ffmpeg seeks into the already-downloaded files.
    Returns number of clips extracted.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    extracted = 0
    for i, w in enumerate(windows):
        duration = w.end_sec - w.start_sec
        out_path = output_dir / f"{site_slug}_stitched_{i + 1:04d}_{int(w.start_sec)}s.mp4"

        cmd = [
            ffmpeg_bin, "-y",
            "-ss", str(w.start_sec), "-t", str(duration), "-i", str(top_path),
            "-ss", str(w.start_sec), "-t", str(duration), "-i", str(bot_path),
            "-filter_complex", "[0:v][1:v]vstack=inputs=2[out]",
            "-map", "[out]",
            "-map", "1:a",
            "-c:v", "libx264", "-preset", "fast", "-b:v", "4000k",
            "-c:a", "aac",
            str(out_path),
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode == 0:
            extracted += 1
            log.debug("Stitched clip %d/%d: %s", i + 1, len(windows), out_path.name)
        else:
            log.warning("ffmpeg vstack failed for window %.1f-%.1fs: %s",
                        w.start_sec, w.end_sec, result.stderr[-200:])

    return extracted


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="VideoSynthApp daily pipeline")
    p.add_argument("--config", default="config/config.yaml", help="Path to config.yaml")
    p.add_argument("--date", default=None, help="Date to process (YYYY-MM-DD). Defaults to today.")
    p.add_argument("--site", default=None, nargs="+", help="Run only these sites (output_slug). Accepts multiple: --site BirdBox3 BirdBox4")
    p.add_argument("--list-cameras", action="store_true", help="Print camera list from NVR and exit")
    p.add_argument("--dry-run", action="store_true", help="Skip NVR downloads; use existing temp files")
    p.add_argument("--download-only", action="store_true", help="Download footage then exit (skip detection, stitching, narration)")
    p.add_argument("--estimate-cost", action="store_true", help="Detect + catalog, print projected Claude Vision cost, then exit (no judging)")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Per-camera download
# ---------------------------------------------------------------------------

def _download_camera(
    cfg: AppConfig,
    camera_id: str,
    camera_label: str,
    raw_dir: Path,
    start_ms: int,
    end_ms: int,
    dry_run: bool,
) -> Path | None:
    out = raw_dir / f"{camera_label}.mp4"
    if dry_run:
        if out.exists():
            log.info("[dry-run] Using existing file: %s", out.name)
            return out
        log.warning("[dry-run] No existing file for %s, skipping", camera_label)
        return None
    try:
        return download_video(
            cfg.nvr,
            camera_id,
            start_ms,
            end_ms,
            out,
            skip_if_exists=cfg.pipeline.skip_download_if_exists,
            ffmpeg_bin=cfg.paths.ffmpeg_bin,
            keep_chunks=cfg.pipeline.keep_chunks,
        )
    except Exception as exc:
        log.error("Download failed for camera '%s': %s", camera_label, exc)
        return None


# ---------------------------------------------------------------------------
# Per-camera detection + clip extraction
# ---------------------------------------------------------------------------

def _detect_and_extract(
    cfg: AppConfig,
    cam: CameraConfig,
    video_path: Path,
    clips_dir: Path,
    start_ms: int,
    model,
    model_lock: threading.Lock | None,
    decoder_threads: int = 0,
    resolved_mode: str = "arrivals",
    scan_bounds: tuple[float, float] = (0.0, float("inf")),
) -> tuple[list[ExtractedClip], list[DetectionEvent]]:
    """Detect in one camera and extract its clips. Thread-safe (no DB access here).

    resolved_mode is 'arrivals' (presence path, unchanged) or 'activity'
    (count/motion/audio change-detection). Returns (clips, raw_events).
    """
    log.info("Detecting in camera '%s' (%s) [mode=%s]...", cam.label, video_path.name, resolved_mode)
    if cam.bird_confidence is not None:
        det_config = _replace(cfg.detection, bird_confidence=cam.bird_confidence)
        log.info("  Using camera-specific bird confidence: %.2f", cam.bird_confidence)
    else:
        det_config = cfg.detection

    try:
        if resolved_mode == "activity":
            events, signals = detect_signals_in_video(
                model, video_path, det_config, model_lock=model_lock,
                decoder_threads=decoder_threads,
                scan_start_sec=scan_bounds[0], scan_end_sec=scan_bounds[1],
            )
            audio_rms = None
            if cfg.detection.compute_audio:
                audio_rms = compute_audio_rms(cfg.paths.ffmpeg_bin, video_path, interval_sec=1.0)
            # Motion (pixel-diff) is off by default — it can't tell IR sensor grain from a
            # real animal, so it floods empty/night footage with false clips. Clips come
            # from YOLO detections instead. inf threshold = no motion anchors.
            motion_z = (cfg.detection.activity_motion_sensitivity
                        if cfg.detection.activity_use_motion else float("inf"))
            windows = build_candidate_windows(
                signals, audio_rms,
                padding_sec=cfg.detection.clip_padding_seconds,
                min_gap_sec=cfg.detection.activity_min_gap_seconds,
                motion_z=motion_z,
                audio_z=cfg.detection.activity_audio_sensitivity,
                min_stable_frames=cfg.detection.activity_min_stable_frames,
            )
        else:
            events = detect_in_video(model, video_path, det_config, model_lock=model_lock,
                                     decoder_threads=decoder_threads)
            windows = merge_detection_windows(
                events,
                padding_sec=cfg.detection.clip_padding_seconds,
                merge_threshold_sec=cfg.detection.iou_merge_threshold_seconds,
            )
    except Exception as exc:
        log.error("Detection failed for '%s': %s", cam.label, exc)
        return [], []

    # Save per-event confidence scores for analysis
    csv_path = clips_dir / f"{cam.label}_detections.csv"
    save_events_csv(events, csv_path, cam.label)

    if not windows:
        log.info("No candidate windows in camera '%s'", cam.label)
        return [], events

    cam_clips_dir = ensure_dir(clips_dir / cam.label)
    clips = extract_all_clips(
        cfg.paths.ffmpeg_bin,
        video_path,
        windows,
        cam_clips_dir,
        cam.label,
        epoch_start_ms=start_ms,
    )
    return clips, events


# ---------------------------------------------------------------------------
# Per-site finalization (stitch + narrate + cleanup)
# ---------------------------------------------------------------------------

def _finalize_site(
    cfg: AppConfig,
    site: SiteConfig,
    date_str: str,
    all_clips: list[ExtractedClip],
    raw_dir: Path,
    clips_dir: Path,
    conn,
    clip_ids: dict[str, int],
) -> bool:
    """Stitch clips, generate narration, persist keeper clips, and clean temp."""
    site_out_dir = ensure_dir(cfg.paths.output_dir / date_str / site.output_slug)

    log.info("Total clips across all cameras for '%s': %d", site.name, len(all_clips))

    # Stitch daily digest (reads clips from their temp locations — do this BEFORE moving them)
    output_video = site_out_dir / f"{site.output_slug}_{date_str}.mp4"
    stitched = stitch_site_video(
        cfg.paths.ffmpeg_bin,
        all_clips,
        output_video,
        temp_dir=clips_dir,
    )

    # Narration (text)
    script_path = site_out_dir / f"{site.output_slug}_{date_str}.txt"
    narration = generate_site_narration(cfg.claude, site.name, date_str, all_clips)
    save_script(narration, script_path)

    # Persist keeper clips to the durable library (output/DATE/SITE/clips/) and
    # repoint the catalog rows. This is what makes clips a durable asset the
    # Video Producer can use later, instead of temp scaffolding.
    if cfg.pipeline.keep_clips and all_clips:
        lib = ensure_dir(site_out_dir / cfg.pipeline.clips_library_subdir)
        moved = 0
        for clip in all_clips:
            try:
                if not clip.path.exists():
                    continue
                dest = lib / clip.path.name
                shutil.move(str(clip.path), str(dest))
                cid = clip_ids.get(str(clip.path))
                if cid is not None:
                    catalog.update_clip_path(conn, cid, str(dest))
                moved += 1
            except OSError as exc:
                log.warning("Could not move clip %s: %s", clip.path.name, exc)
        log.info("Persisted %d clip(s) to library: %s", moved, lib)

    # Cleanup temp (raw 24h always safe to delete; clips_dir only after keepers moved)
    if cfg.pipeline.cleanup_temp_on_success:
        for d in (raw_dir, clips_dir):
            try:
                shutil.rmtree(d)
            except OSError as exc:
                log.warning("Could not clean temp dir %s: %s", d, exc)
        log.info("Temp files cleaned up for site '%s'", site.name)

    if stitched:
        log.info("Site '%s' complete: %s", site.name, stitched)
    else:
        log.warning("Site '%s' produced no digest video (zero clips?)", site.name)

    return True


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> int:
    args = parse_args()

    cfg = load_config(args.config)
    yesterday = (datetime.now() - timedelta(days=1)).strftime("%Y-%m-%d")
    date_str = args.date or yesterday

    log_file = setup_logging(cfg.paths.log_dir, date_str)
    log.info("VideoSynthApp starting | date=%s dry_run=%s download_only=%s",
             date_str, args.dry_run, args.download_only)
    log.info("Log file: %s  (live 'latest' at %s)", log_file, cfg.paths.log_dir / "latest.log")

    # --list-cameras helper
    if args.list_cameras:
        cameras = get_camera_list(cfg.nvr)
        print(f"\n{'ID':<30} {'Name':<40} {'State'}")
        print("-" * 80)
        for cam in cameras:
            print(f"{cam.get('id','?'):<30} {cam.get('name','?'):<40} {cam.get('state','?')}")
        return 0

    start_ms, end_ms = date_epoch_ms_range(date_str)
    log.info(
        "Footage window: %s 00:00:00 -> 23:59:59 local (%d -> %d ms)",
        date_str, start_ms, end_ms,
    )

    # Filter sites if --site flag used
    sites = cfg.sites
    if args.site:
        slugs = set(args.site)
        sites = [s for s in cfg.sites if s.output_slug in slugs]
        missing = slugs - {s.output_slug for s in sites}
        if missing:
            log.error("No site(s) found with slug(s): %s", ", ".join(sorted(missing)))
            return 1

    # Drop disabled sites (site.enabled=false)
    sites = [s for s in sites if s.enabled]
    if not sites:
        log.error("No enabled sites to process.")
        return 1

    total_cameras = sum(sum(1 for c in s.cameras if c.enabled) for s in sites)

    # Open the catalog (created if missing) — main-thread writes only
    conn = catalog.connect(cfg.catalog.db_path)
    catalog.init_db(conn)
    log.info("Catalog: %s", cfg.catalog.db_path)

    # Pre-authenticate once so parallel download threads don't race the login endpoint
    # (only if some enabled site actually needs a download this run)
    if any(s.download for s in sites) and not args.dry_run:
        warm_session(cfg.nvr)

    # Load YOLO model once for all sites
    model = load_model(cfg.paths.yolo_model)
    model_lock = threading.Lock()

    t0 = time.time()

    # ==================================================================
    # PHASE 1: Global Download — all cameras from all sites
    # ==================================================================
    log.info("=" * 60)
    log.info("PHASE 1: Downloading all cameras (%d sites, %d cameras)",
             len(sites), total_cameras)
    log.info("=" * 60)

    # Build per-site directory mapping
    site_dirs: dict[str, tuple[Path, Path]] = {}  # slug -> (raw_dir, clips_dir)
    for site in sites:
        raw_dir = ensure_dir(cfg.paths.temp_dir / date_str / "raw" / site.output_slug)
        clips_dir = ensure_dir(cfg.paths.temp_dir / date_str / "clips" / site.output_slug)
        site_dirs[site.output_slug] = (raw_dir, clips_dir)

    # Flat list of all download tasks
    downloaded_by_site: dict[str, list[tuple[CameraConfig, Path]]] = defaultdict(list)

    with ThreadPoolExecutor(max_workers=cfg.pipeline.max_parallel_downloads) as pool:
        futures = {}
        for site in sites:
            raw_dir, _ = site_dirs[site.output_slug]
            # Per-site: honor --dry-run globally and site.download=false locally
            site_dry = args.dry_run or (not site.download)
            for cam in site.cameras:
                if not cam.enabled:
                    continue
                fut = pool.submit(
                    _download_camera, cfg, cam.id, cam.label,
                    raw_dir, start_ms, end_ms, site_dry,
                )
                futures[fut] = (site.output_slug, cam)

        for fut in as_completed(futures):
            site_slug, cam = futures[fut]
            path = fut.result()
            if path is not None:
                downloaded_by_site[site_slug].append((cam, path))

    total_downloaded = sum(len(v) for v in downloaded_by_site.values())
    log.info("Downloads complete: %d/%d cameras succeeded", total_downloaded, total_cameras)

    if args.download_only:
        elapsed = format_duration(time.time() - t0)
        log.info("--download-only flag set; exiting after Phase 1 (%s)", elapsed)
        return 0

    # ==================================================================
    # PHASE 2: Global Detection — all cameras through one pool
    # ==================================================================
    # Limit ffmpeg decoder threads per capture to prevent oversubscription.
    # Each cv2.VideoCapture defaults to ~16 internal ffmpeg threads.
    # With N parallel detections that creates N × 16 threads, overwhelming
    # the OS scheduler.  Cap so total decode threads ≈ logical CPU count.
    cpu_count = os.cpu_count() or 24
    decoder_threads = max(1, cpu_count // cfg.pipeline.max_parallel_detections)
    log.info("Decoder threads per camera: %d (for %d parallel detections on %d logical CPUs)",
             decoder_threads, cfg.pipeline.max_parallel_detections, cpu_count)

    log.info("=" * 60)
    log.info("PHASE 2: Running detection on %d cameras (pool size: %d)",
             total_downloaded, cfg.pipeline.max_parallel_detections)
    log.info("=" * 60)

    site_clips: dict[str, list[ExtractedClip]] = defaultdict(list)
    site_events: dict[str, list[DetectionEvent]] = defaultdict(list)
    site_mode: dict[str, str] = {}   # slug -> resolved 'arrivals'|'activity'

    with ThreadPoolExecutor(max_workers=cfg.pipeline.max_parallel_detections) as pool:
        futures = {}
        for site in sites:
            _, clips_dir = site_dirs[site.output_slug]
            mode = phase_state.resolve_detection_mode(
                site.effective_mode(cfg.detection), conn, site.output_slug
            )
            site_mode[site.output_slug] = mode
            sw = site.effective_scan_window(cfg.detection)
            lo, hi = sw.bounds_seconds()
            scan_bounds = (float(lo), float("inf") if sw.is_full_day() else float(hi))
            if not sw.is_full_day():
                log.info("Site '%s': scan window %s-%s", site.name, sw.start, sw.end)
            for cam, video_path in downloaded_by_site.get(site.output_slug, []):
                fut = pool.submit(
                    _detect_and_extract, cfg, cam, video_path,
                    clips_dir, start_ms, model, model_lock,
                    decoder_threads=decoder_threads,
                    resolved_mode=mode, scan_bounds=scan_bounds,
                )
                futures[fut] = (site.output_slug, cam)

        for fut in as_completed(futures):
            site_slug, cam = futures[fut]
            try:
                clips, events = fut.result()
                site_clips[site_slug].extend(clips)
                site_events[site_slug].extend(events)
            except Exception as exc:
                log.error("Camera '%s' failed: %s", cam.label, exc)

    total_clips = sum(len(v) for v in site_clips.values())
    log.info("Detection complete: %d total clips across %d sites",
             total_clips, len(site_clips))

    # ==================================================================
    # Catalog every extracted clip (main thread; detection threads never touch DB)
    # ==================================================================
    site_clip_ids: dict[str, dict[str, int]] = defaultdict(dict)
    for site in sites:
        for clip in site_clips.get(site.output_slug, []):
            w = clip.window
            abs_start = clip.epoch_start_ms + int(w.start_sec * 1000)
            abs_end = clip.epoch_start_ms + int(w.end_sec * 1000)
            cid = catalog.upsert_clip(
                conn, site=site.output_slug, camera=clip.camera_label, date=date_str,
                abs_start_ms=abs_start, abs_end_ms=abs_end, duration_sec=w.duration_sec,
                trigger_type=w.trigger_type, max_conf=w.max_confidence,
                count_start=w.count_start, count_end=w.count_end,
                motion_peak=w.motion_peak, audio_peak=w.audio_peak,
                file_path=str(clip.path),
            )
            site_clip_ids[site.output_slug][str(clip.path)] = cid
    log.info("Catalogued %d clip(s)", sum(len(v) for v in site_clip_ids.values()))

    # --estimate-cost: report projected Claude Vision cost and exit before judging
    if args.estimate_cost:
        per = judge.estimate_cost_per_clip(cfg.claude, cfg.judgment)
        print("\n=== Claude Vision cost estimate (no API calls made) ===")
        grand = 0
        for site in sites:
            n = len(site_clips.get(site.output_slug, []))
            grand += n
            print(f"  {site.output_slug:16s} {n:6d} clips  ~${n * per:8.2f}   [{site_mode.get(site.output_slug)}]")
        print(f"  {'TOTAL':16s} {grand:6d} clips  ~${grand * per:8.2f}   "
              f"(@ ${per:.4f}/clip, model={cfg.claude.judgment_model}, batches={cfg.claude.use_batches})")
        conn.close()
        return 0

    # ==================================================================
    # PHASE 2.5: Stitched highlight extraction
    # For sites with stream_stitched=True, vstack the already-downloaded
    # top/bottom camera files on-the-fly for each detection window.
    # No NAS or intermediate stitched file needed.
    # ==================================================================
    # NOTE: Phase 2.5 is being relocated into the Video Producer's Shorts renderer.
    # For activity-mode (occupied) sites it would rebuild the whole-day blob, so it
    # runs only for arrivals-mode sites here; occupied-box stitching is deferred to
    # the Video Producer (which stitches only judged, selected clips).
    for s in sites:
        if s.stream_stitched and site_mode.get(s.output_slug) == "activity":
            log.info("'%s': stitched highlights deferred to Video Producer (activity mode)", s.name)
    stitched_sites = [s for s in sites
                      if s.stream_stitched and site_mode.get(s.output_slug) == "arrivals"]
    if stitched_sites:
        log.info("=" * 60)
        log.info("PHASE 2.5: Extracting stitched highlights (%d sites)", len(stitched_sites))
        log.info("=" * 60)
        for site in stitched_sites:
            events = site_events.get(site.output_slug, [])
            if not events:
                log.info("No detections for '%s', skipping stitched highlights", site.name)
                continue

            cam_files = downloaded_by_site.get(site.output_slug, [])
            top_path = next((p for c, p in cam_files if c.stream_position == "top"), None)
            bot_path = next((p for c, p in cam_files if c.stream_position == "bottom"), None)
            if not top_path or not bot_path:
                log.warning("'%s': missing top or bottom camera file for stitched highlights, skipping", site.name)
                continue

            windows = merge_detection_windows(
                events,
                padding_sec=cfg.detection.clip_padding_seconds,
                merge_threshold_sec=cfg.detection.iou_merge_threshold_seconds,
            )
            highlights_dir = ensure_dir(
                cfg.paths.output_dir / date_str / site.output_slug / "stitched_highlights"
            )
            n = _extract_vstack_highlights(
                cfg.paths.ffmpeg_bin, site.output_slug, top_path, bot_path, windows, highlights_dir
            )
            log.info("Stitched highlights for '%s': %d clips -> %s", site.name, n, highlights_dir)

    # ==================================================================
    # PHASE 2.7: Claude Vision judgment (writes tags + observations)
    # ==================================================================
    if cfg.judgment.enabled:
        log.info("=" * 60)
        log.info("PHASE 2.7: Claude Vision judgment")
        log.info("=" * 60)
        try:
            judge.run_judgment_phase(cfg, conn, date_str, sites)
        except Exception as exc:  # noqa: BLE001 - judging is best-effort; never abort the run
            log.error("Judgment phase failed: %s", exc)

    # ==================================================================
    # PHASE 2.8: phase-state update + auto-label mining
    # ==================================================================
    try:
        phase_state.update_phase_state(cfg, conn, date_str, sites)
    except Exception as exc:  # noqa: BLE001
        log.error("Phase-state update failed: %s", exc)
    try:
        autolabel.run_autolabel_phase(cfg, conn, date_str, sites, model=model)
    except Exception as exc:  # noqa: BLE001
        log.error("Auto-label phase failed: %s", exc)

    # ==================================================================
    # PHASE 3: Per-site finalize — stitch + narrate + persist clips (sequential)
    # ==================================================================
    log.info("=" * 60)
    log.info("PHASE 3: Stitching, narration, and clip persistence")
    log.info("=" * 60)

    succeeded = 0
    failed = 0
    for site in sites:
        clips = site_clips.get(site.output_slug, [])
        raw_dir, clips_dir = site_dirs[site.output_slug]
        if not downloaded_by_site.get(site.output_slug):
            log.error("No videos downloaded for site '%s'. Skipping.", site.name)
            failed += 1
            continue
        ok = _finalize_site(cfg, site, date_str, clips, raw_dir, clips_dir,
                            conn, site_clip_ids.get(site.output_slug, {}))
        if ok:
            succeeded += 1
        else:
            failed += 1

    conn.close()
    elapsed = format_duration(time.time() - t0)
    log.info(
        "Run complete in %s | %d site(s) succeeded, %d failed",
        elapsed,
        succeeded,
        failed,
    )
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
