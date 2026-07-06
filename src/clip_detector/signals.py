"""
Turn per-frame detection signals into sparse candidate clip windows for the
occupied-nest ('activity') path.

The detector (YOLO) produces a `FrameSignal` per sampled frame (count / max_conf /
motion), all computed locally for free. This module does cheap arithmetic on those
number-series to locate *changes* — count transitions plus motion/audio spikes —
and expands each into a short clip window. An occupied box that would otherwise be
"one 24h blob" of constant presence becomes ~30-200 short windows.

No pixels or API calls here — this is pure signal processing.
"""

from __future__ import annotations

import logging
from bisect import bisect_left, bisect_right

import numpy as np

from .detector import ClipWindow, FrameSignal

log = logging.getLogger(__name__)


def _debounce_counts(counts: list[int], min_stable_frames: int) -> list[int]:
    """
    Suppress YOLO flicker: a new count value is only accepted once it has held
    steady for `min_stable_frames` consecutive samples. Returns a same-length
    'stable count' series. min_stable_frames<=1 is a no-op (returns counts).
    """
    if not counts:
        return []
    if min_stable_frames <= 1:
        return list(counts)
    stable = [counts[0]] * len(counts)
    cur = counts[0]
    run_val = counts[0]
    run_len = 1
    for i in range(1, len(counts)):
        if counts[i] == run_val:
            run_len += 1
        else:
            run_val = counts[i]
            run_len = 1
        if run_len >= min_stable_frames:
            cur = run_val
        stable[i] = cur
    return stable


def _classify(prev: int, new: int) -> str:
    if new > prev:
        return "arrival" if prev == 0 else "second_bird"
    return "unattended" if new == 0 else "departure"


def _spike_threshold(values: list[float], z: float) -> float:
    """
    Robust-z threshold (median + z*MAD*1.4826). Falls back to mean + z*std when
    MAD==0 (a near-constant baseline with rare spikes — MAD collapses but std
    doesn't). inf only when there is truly no variation at all.
    """
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return float("inf")
    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med)))
    if mad > 0.0:
        return med + z * mad * 1.4826
    std = float(np.std(arr))
    if std == 0.0:
        return float("inf")
    return float(np.mean(arr)) + z * std


def build_candidate_windows(
    signals: list[FrameSignal],
    audio_rms: dict[int, float] | None = None,
    *,
    padding_sec: float = 6.0,
    min_gap_sec: float = 20.0,
    motion_z: float = 3.0,
    audio_z: float = 3.0,
    min_stable_frames: int = 2,
    audio_interval_sec: float = 1.0,
) -> list[ClipWindow]:
    """
    Build clip windows from frame signals.

    Anchors = count transitions (arrival / second_bird / departure / unattended)
    + robust-z motion spikes + robust-z audio spikes (if audio_rms given). Each
    anchor expands to [ts-padding, ts+padding]; windows closer than min_gap_sec
    merge, unioning their trigger types.
    """
    if not signals:
        return []

    signals = sorted(signals, key=lambda s: s.timestamp_sec)
    ts_arr = [s.timestamp_sec for s in signals]
    counts = [s.count for s in signals]
    stable = _debounce_counts(counts, min_stable_frames)

    anchors: list[tuple[float, str]] = []

    # 1. count transitions
    for i in range(1, len(stable)):
        if stable[i] != stable[i - 1]:
            anchors.append((ts_arr[i], _classify(stable[i - 1], stable[i])))

    # 2. motion spikes
    mth = _spike_threshold([s.motion for s in signals], motion_z)
    if mth != float("inf"):
        for s in signals:
            if s.motion >= mth:
                anchors.append((s.timestamp_sec, "motion"))

    # 3. audio spikes
    audio_items = sorted(audio_rms.items()) if audio_rms else []
    if audio_items:
        ath = _spike_threshold([v for _, v in audio_items], audio_z)
        if ath != float("inf"):
            for idx, v in audio_items:
                if v >= ath:
                    anchors.append((idx * audio_interval_sec, "audio"))

    if not anchors:
        log.info("build_candidate_windows: no anchors from %d signals", len(signals))
        return []

    anchors.sort(key=lambda a: a[0])

    # expand + merge
    raw = [(max(0.0, ts - padding_sec), ts + padding_sec, {trig}) for ts, trig in anchors]
    merged: list[tuple[float, float, set[str]]] = []
    cs, ce, ctr = raw[0][0], raw[0][1], set(raw[0][2])
    for s_, e_, tr in raw[1:]:
        if s_ <= ce + min_gap_sec:
            ce = max(ce, e_)
            ctr |= tr
        else:
            merged.append((cs, ce, ctr))
            cs, ce, ctr = s_, e_, set(tr)
    merged.append((cs, ce, ctr))

    # finalize with per-window signal stats
    windows: list[ClipWindow] = []
    for cs, ce, ctr in merged:
        lo = bisect_left(ts_arr, cs)
        hi = bisect_right(ts_arr, ce)
        if hi <= lo:
            idx = min(max(lo, 0), len(signals) - 1)
            lo, hi = idx, idx + 1
        seg = signals[lo:hi]
        seg_stable = stable[lo:hi]
        motion_peak = max((s.motion for s in seg), default=0.0)
        max_conf = max((s.max_conf for s in seg), default=0.0)
        has_bird = any(s.count > 0 for s in seg)
        audio_peak = 0.0
        if audio_items:
            audio_peak = max(
                (v for idx, v in audio_items if cs <= idx * audio_interval_sec <= ce),
                default=0.0,
            )
        windows.append(ClipWindow(
            start_sec=cs,
            end_sec=ce,
            classes_seen=["Bird"] if has_bird else [],
            max_confidence=max_conf,
            trigger_type=",".join(sorted(ctr)),
            count_start=seg_stable[0] if seg_stable else 0,
            count_end=seg_stable[-1] if seg_stable else 0,
            motion_peak=motion_peak,
            audio_peak=audio_peak,
        ))

    total = sum(w.duration_sec for w in windows)
    log.info("build_candidate_windows: %d signals -> %d anchors -> %d windows (%.0fs total)",
             len(signals), len(anchors), len(windows), total)
    return windows
