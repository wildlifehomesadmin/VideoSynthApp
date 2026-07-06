"""
YOLOv11 bird/animal detection engine.

Processes a video file by sampling every Nth frame and running YOLOv11
inference. Nearby detections are merged into clip windows with padding.
"""

from __future__ import annotations

import csv
import logging
import re
import subprocess
import threading
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from ..common.config import DetectionConfig

log = logging.getLogger(__name__)

# Fallback class names for COCO model (used if model.names is unavailable)
_FALLBACK_NAMES = {14: "bird"}


@dataclass
class DetectionEvent:
    timestamp_sec: float
    class_id: int
    class_name: str
    confidence: float


@dataclass
class FrameSignal:
    """Per-sampled-frame signals used by the occupied-nest ('activity') path."""
    timestamp_sec: float
    count: int           # # detections over threshold (0 included)
    max_conf: float      # highest detection confidence in the frame (0 if none)
    motion: float = 0.0  # mean abs-diff of a downscaled gray frame vs the previous sample


@dataclass
class ClipWindow:
    start_sec: float
    end_sec: float
    classes_seen: list[str] = field(default_factory=list)
    max_confidence: float = 0.0
    # --- occupied-nest metadata (defaulted so the presence path is unchanged) ---
    trigger_type: str = "presence"   # presence | arrival | departure | second_bird | unattended | motion | audio (merged: comma-joined)
    count_start: int = 0
    count_end: int = 0
    motion_peak: float = 0.0
    audio_peak: float = 0.0

    @property
    def duration_sec(self) -> float:
        return self.end_sec - self.start_sec


def load_model(model_path: Path):
    """Load YOLOv11 model. Downloads weights automatically on first use."""
    import torch
    from ultralytics import YOLO  # import here to allow import-time use without GPU

    device = "cuda" if torch.cuda.is_available() else "cpu"
    log.info("Loading YOLO model from %s (device=%s)", model_path, device)
    model = YOLO(str(model_path))
    model.to(device)
    # Log class names so user can verify the model matches their config
    if hasattr(model, "names") and model.names:
        log.info("YOLO model loaded | classes: %s | device: %s", model.names, model.device)
    else:
        log.info("YOLO model loaded | device: %s", device)
    return model


def _get_class_name(model, cls_id: int) -> str:
    """Get human-readable class name from model or fallback."""
    if hasattr(model, "names") and model.names and cls_id in model.names:
        return model.names[cls_id]
    return _FALLBACK_NAMES.get(cls_id, str(cls_id))


def detect_in_video(
    model,
    video_path: Path,
    config: DetectionConfig,
    model_lock: threading.Lock | None = None,
    decoder_threads: int = 0,
) -> list[DetectionEvent]:  # noqa: C901
    """
    Sample every Nth frame from video_path and run YOLO detection in batches.
    Returns a list of DetectionEvent for frames where target classes are found.

    If model_lock is provided, it is acquired around model() calls to allow
    safe sharing of a single model across threads.

    decoder_threads controls ffmpeg's internal thread count per capture.
    0 = OpenCV default (~16). Lower values prevent thread oversubscription
    when running many detections in parallel.
    """
    if decoder_threads > 0:
        cap = cv2.VideoCapture(str(video_path), cv2.CAP_FFMPEG,
                               [cv2.CAP_PROP_N_THREADS, decoder_threads])
    else:
        cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    interval = config.frame_sample_interval
    target_set = set(config.target_classes)
    batch_size = config.batch_size
    use_half = config.half_precision

    log.info(
        "Detecting in %s | fps=%.1f total_frames=%d sample_interval=%d batch_size=%d half=%s",
        video_path.name, fps, total_frames, interval, batch_size, use_half,
    )

    events: list[DetectionEvent] = []
    frame_idx = 0
    sampled = 0
    detected_frames = 0
    log_every_frames = int(fps * 1800)  # log every 30 min of video time
    next_log_at = log_every_frames

    # Batch buffers
    frame_buffer: list = []
    index_buffer: list[int] = []

    def _process_batch() -> None:
        nonlocal detected_frames
        if not frame_buffer:
            return
        if model_lock is not None:
            model_lock.acquire()
        try:
            results_list = model(frame_buffer, verbose=False, half=use_half, device=model.device)
        finally:
            if model_lock is not None:
                model_lock.release()

        for batch_idx, result in enumerate(results_list):
            if result.boxes is None:
                continue
            fidx = index_buffer[batch_idx]
            for box in result.boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                if cls_id in target_set and conf >= config.bird_confidence:
                    ts = fidx / fps
                    name = _get_class_name(model, cls_id)
                    events.append(
                        DetectionEvent(
                            timestamp_sec=ts,
                            class_id=cls_id,
                            class_name=name,
                            confidence=conf,
                        )
                    )
                    detected_frames += 1

        frame_buffer.clear()
        index_buffer.clear()

    try:
        while True:
            ret = cap.grab()
            if not ret:
                break

            if frame_idx >= next_log_at:
                pct = (frame_idx / total_frames * 100) if total_frames else 0
                video_hours = frame_idx / fps / 3600
                log.info("  Detection progress: %.0f%% (%.1fh of video scanned, %d events so far)",
                         pct, video_hours, len(events))
                next_log_at += log_every_frames

            if frame_idx % interval == 0:
                ret, frame = cap.retrieve()
                if not ret:
                    frame_idx += 1
                    continue

                sampled += 1
                frame_buffer.append(frame)
                index_buffer.append(frame_idx)

                if len(frame_buffer) >= batch_size:
                    _process_batch()

            frame_idx += 1

        # Process remaining frames in the buffer
        _process_batch()

    finally:
        cap.release()

    log.info(
        "Detection complete: %d frames sampled, %d detection events found",
        sampled,
        len(events),
    )
    return events


def detect_signals_in_video(
    model,
    video_path: Path,
    config: DetectionConfig,
    model_lock: threading.Lock | None = None,
    decoder_threads: int = 0,
    scan_start_sec: float = 0.0,
    scan_end_sec: float = float("inf"),
) -> tuple[list[DetectionEvent], list[FrameSignal]]:  # noqa: C901
    """
    Like `detect_in_video`, but ALSO records a `FrameSignal` per sampled frame
    (bird count, max confidence, motion energy) for the occupied-nest path.

    Returns (events, signals). `events` are identical to `detect_in_video` so the
    presence path / CSV stay consistent. `signals` is time-ordered and includes
    count==0 frames (needed to detect 0↔1 transitions).

    scan_start_sec / scan_end_sec bound which frames are processed (seconds since
    the video start, i.e. seconds-of-day for a midnight-to-midnight export). The
    scan stops early once past scan_end_sec.

    NOTE: this deliberately duplicates the decode/batch structure of
    `detect_in_video` rather than editing the verified function. Keep the shared
    logic identical; only the signal capture is added.
    """
    if decoder_threads > 0:
        cap = cv2.VideoCapture(str(video_path), cv2.CAP_FFMPEG,
                               [cv2.CAP_PROP_N_THREADS, decoder_threads])
    else:
        cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    interval = config.frame_sample_interval
    target_set = set(config.target_classes)
    batch_size = config.batch_size
    use_half = config.half_precision

    log.info(
        "Detecting (signals) in %s | fps=%.1f total_frames=%d interval=%d window=[%.0f,%.0f)s",
        video_path.name, fps, total_frames, interval, scan_start_sec, scan_end_sec,
    )

    events: list[DetectionEvent] = []
    signals: list[FrameSignal] = []
    signal_by_idx: dict[int, FrameSignal] = {}
    prev_small = None
    frame_idx = 0
    sampled = 0
    log_every_frames = int(fps * 1800)

    # Seek straight to the window start instead of spooling every frame from 0.
    # POS_FRAMES lands on the nearest keyframe at/before the target (a few seconds'
    # slop); the `ts < scan_start_sec` guard in the loop trims that remainder exactly.
    # Reading back the actual position keeps frame_idx honest if the seek under-shoots.
    if scan_start_sec > 0.0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(scan_start_sec * fps))
        pos = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
        if pos > 0:
            frame_idx = pos
            log.info("  Seek: jumped to frame %d (~%.0fs) - skipped pre-window decode",
                     frame_idx, frame_idx / fps)
        else:
            log.info("  Seek unsupported/failed; falling back to sequential decode from 0")

    next_log_at = frame_idx + log_every_frames

    frame_buffer: list = []
    index_buffer: list[int] = []

    def _process_batch() -> None:
        if not frame_buffer:
            return
        if model_lock is not None:
            model_lock.acquire()
        try:
            results_list = model(frame_buffer, verbose=False, half=use_half, device=model.device)
        finally:
            if model_lock is not None:
                model_lock.release()

        for batch_idx, result in enumerate(results_list):
            if result.boxes is None:
                continue
            fidx = index_buffer[batch_idx]
            sig = signal_by_idx[fidx]
            for box in result.boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                if cls_id in target_set and conf >= config.bird_confidence:
                    events.append(DetectionEvent(
                        timestamp_sec=fidx / fps,
                        class_id=cls_id,
                        class_name=_get_class_name(model, cls_id),
                        confidence=conf,
                    ))
                    sig.count += 1
                    if conf > sig.max_conf:
                        sig.max_conf = conf

        frame_buffer.clear()
        index_buffer.clear()

    try:
        while True:
            ret = cap.grab()
            if not ret:
                break

            if frame_idx >= next_log_at:
                pct = (frame_idx / total_frames * 100) if total_frames else 0
                log.info("  Signal progress: %.0f%% (%d sampled, %d events)",
                         pct, sampled, len(events))
                next_log_at += log_every_frames

            if frame_idx % interval == 0:
                ts = frame_idx / fps
                if ts >= scan_end_sec:
                    break                      # chronological — nothing more in window
                if ts < scan_start_sec:
                    frame_idx += 1
                    continue

                ret, frame = cap.retrieve()
                if not ret:
                    frame_idx += 1
                    continue

                sampled += 1
                small = cv2.cvtColor(cv2.resize(frame, (160, 90)), cv2.COLOR_BGR2GRAY)
                motion = 0.0 if prev_small is None else float(np.mean(cv2.absdiff(small, prev_small)))
                prev_small = small

                sig = FrameSignal(timestamp_sec=ts, count=0, max_conf=0.0, motion=motion)
                signal_by_idx[frame_idx] = sig
                signals.append(sig)
                frame_buffer.append(frame)
                index_buffer.append(frame_idx)

                if len(frame_buffer) >= batch_size:
                    _process_batch()

            frame_idx += 1

        _process_batch()

    finally:
        cap.release()

    log.info(
        "Signal detection complete: %d frames sampled, %d events, %d signals",
        sampled, len(events), len(signals),
    )
    return events, signals


def compute_audio_rms(
    ffmpeg_bin: str,
    video_path: Path,
    interval_sec: float = 1.0,
) -> dict[int, float]:
    """
    Per-window audio RMS level (dBFS) via a single ffmpeg `astats` pass.
    Returns {window_index: rms_dbfs} where window_index = int(pts_time / interval_sec).
    Louder = higher (less negative). Returns {} if the file has no audio or ffmpeg
    fails — this signal is optional (gated by detection.compute_audio).
    """
    # Group audio into fixed-size frames of `interval_sec`, reset astats each frame,
    # and print the RMS level (with pts_time) to stdout.
    afilter = (
        f"aresample=async=1,asetnsamples=n={max(1, int(44100 * interval_sec))}:p=0,"
        "astats=metadata=1:reset=1,"
        "ametadata=print:file=-:key=lavfi.astats.Overall.RMS_level"
    )
    cmd = [ffmpeg_bin, "-hide_banner", "-nostats", "-i", str(video_path),
           "-map", "0:a:0", "-af", afilter, "-f", "null", "-"]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
    except (subprocess.SubprocessError, OSError) as exc:
        log.warning("compute_audio_rms failed to run ffmpeg: %s", exc)
        return {}

    out = proc.stdout or ""
    rms: dict[int, float] = {}
    cur_time: float | None = None
    for line in out.splitlines():
        line = line.strip()
        m = re.search(r"pts_time:([-\d.]+)", line)
        if m:
            try:
                cur_time = float(m.group(1))
            except ValueError:
                cur_time = None
            continue
        m = re.search(r"RMS_level=(-?\d+(?:\.\d+)?|-?inf)", line)
        if m and cur_time is not None:
            val = m.group(1)
            if val.endswith("inf"):
                continue  # silence; skip (won't be a spike)
            idx = int(cur_time / interval_sec)
            rms[idx] = float(val)
    if not rms:
        log.info("compute_audio_rms: no audio RMS parsed for %s (no audio track?)", video_path.name)
    return rms


def merge_detection_windows(
    events: list[DetectionEvent],
    padding_sec: float,
    merge_threshold_sec: float,
    video_duration_sec: float | None = None,
) -> list[ClipWindow]:
    """
    Collapse detection events into clip windows.

    1. Each event expands into [timestamp - padding, timestamp + padding].
    2. Overlapping or close windows (within merge_threshold_sec gap) are merged.
    3. Windows are clamped to [0, video_duration_sec] if known.
    """
    if not events:
        return []

    # Sort by time
    sorted_events = sorted(events, key=lambda e: e.timestamp_sec)

    # Build raw windows from events
    raw_windows: list[tuple[float, float, str, float]] = []
    for e in sorted_events:
        raw_windows.append((
            max(0.0, e.timestamp_sec - padding_sec),
            e.timestamp_sec + padding_sec,
            e.class_name,
            e.confidence,
        ))

    # Merge overlapping / close windows
    merged: list[ClipWindow] = []
    cur_start, cur_end, cur_class, cur_conf = raw_windows[0]
    classes_in_cur = {cur_class}

    for start, end, cls, conf in raw_windows[1:]:
        if start <= cur_end + merge_threshold_sec:
            # Extend current window
            cur_end = max(cur_end, end)
            cur_conf = max(cur_conf, conf)
            classes_in_cur.add(cls)
        else:
            # Finalize current and start new
            if video_duration_sec:
                cur_end = min(cur_end, video_duration_sec)
            merged.append(ClipWindow(
                start_sec=cur_start,
                end_sec=cur_end,
                classes_seen=sorted(classes_in_cur),
                max_confidence=cur_conf,
            ))
            cur_start, cur_end, cur_class, cur_conf = start, end, cls, conf
            classes_in_cur = {cur_class}

    # Finalize last window
    if video_duration_sec:
        cur_end = min(cur_end, video_duration_sec)
    merged.append(ClipWindow(
        start_sec=cur_start,
        end_sec=cur_end,
        classes_seen=sorted(classes_in_cur),
        max_confidence=cur_conf,
    ))

    log.info(
        "Merged %d events into %d clip windows (total duration: %s)",
        len(events),
        len(merged),
        _fmt_total(merged),
    )
    return merged


def _fmt_total(windows: list[ClipWindow]) -> str:
    total = sum(w.duration_sec for w in windows)
    m, s = divmod(int(total), 60)
    return f"{m}m {s}s"


def save_events_csv(events: list[DetectionEvent], output_path: Path, camera_label: str) -> None:
    """Save detection events to a CSV file for confidence analysis."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["camera", "timestamp_sec", "class_id", "class_name", "confidence"])
        for e in events:
            writer.writerow([camera_label, f"{e.timestamp_sec:.1f}", e.class_id, e.class_name, f"{e.confidence:.4f}"])
    log.info("Saved %d detection events to %s", len(events), output_path.name)
