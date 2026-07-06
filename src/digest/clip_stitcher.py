"""
Sort, deduplicate, and concatenate clips from multiple cameras into
one final video per site using ffmpeg's concat demuxer.
"""

from __future__ import annotations

import logging
import subprocess
from pathlib import Path

from ..clip_detector.clip_extractor import ExtractedClip

log = logging.getLogger(__name__)


def _absolute_start_ms(clip: ExtractedClip) -> int:
    return clip.epoch_start_ms + int(clip.window.start_sec * 1000)


def _absolute_end_ms(clip: ExtractedClip) -> int:
    return clip.epoch_start_ms + int(clip.window.end_sec * 1000)


def _overlap_fraction(a: ExtractedClip, b: ExtractedClip) -> float:
    """Return the fraction of the shorter clip that overlaps with the longer."""
    a_start = _absolute_start_ms(a)
    a_end = _absolute_end_ms(a)
    b_start = _absolute_start_ms(b)
    b_end = _absolute_end_ms(b)

    overlap = max(0, min(a_end, b_end) - max(a_start, b_start))
    shorter_dur = min(a_end - a_start, b_end - b_start)
    if shorter_dur == 0:
        return 0.0
    return overlap / shorter_dur


def deduplicate_clips(clips: list[ExtractedClip]) -> list[ExtractedClip]:
    """
    Sort clips by absolute start time.
    For pairs of clips that overlap by >50% of the shorter clip,
    keep only the one with the higher detection confidence.
    """
    if not clips:
        return []

    sorted_clips = sorted(clips, key=_absolute_start_ms)
    kept: list[ExtractedClip] = [sorted_clips[0]]

    for candidate in sorted_clips[1:]:
        last = kept[-1]
        frac = _overlap_fraction(last, candidate)
        if frac > 0.5:
            # Keep whichever has higher confidence
            if candidate.window.max_confidence > last.window.max_confidence:
                kept[-1] = candidate
                log.debug(
                    "Dedup: replaced %s with %s (higher confidence)",
                    last.path.name,
                    candidate.path.name,
                )
            else:
                log.debug(
                    "Dedup: kept %s over %s (lower confidence)",
                    last.path.name,
                    candidate.path.name,
                )
        else:
            kept.append(candidate)

    log.info("Deduplication: %d clips -> %d clips", len(clips), len(kept))
    return kept


def _write_concat_list(clip_paths: list[Path], concat_file: Path) -> None:
    with open(concat_file, "w", encoding="utf-8") as f:
        for p in clip_paths:
            # ffmpeg concat demuxer needs forward slashes and escaped apostrophes
            escaped = str(p).replace("'", "\\'").replace("\\", "/")
            f.write(f"file '{escaped}'\n")


def _run_ffmpeg(ffmpeg_bin: str, args: list[str]) -> None:
    cmd = [ffmpeg_bin, "-y"] + args
    log.debug("ffmpeg: %s", " ".join(cmd))
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if result.returncode != 0:
        stderr = result.stderr.decode(errors="replace").strip()
        raise RuntimeError(f"ffmpeg concat failed (exit {result.returncode}): {stderr[-500:]}")


def stitch_site_video(
    ffmpeg_bin: str,
    clips: list[ExtractedClip],
    output_video_path: Path,
    temp_dir: Path,
) -> Path | None:
    """
    Deduplicate, sort, and concatenate all clips into a single site video.
    Returns the output path, or None if no clips could be stitched.
    """
    if not clips:
        log.warning("No clips to stitch")
        return None

    deduped = deduplicate_clips(clips)
    if not deduped:
        log.warning("All clips were removed during deduplication")
        return None

    # Filter to only clips that still exist on disk
    valid = [c for c in deduped if c.path.exists() and c.path.stat().st_size > 0]
    if not valid:
        log.warning("No valid clip files found on disk after deduplication")
        return None

    concat_file = temp_dir / "concat_list.txt"
    _write_concat_list([c.path for c in valid], concat_file)

    output_video_path.parent.mkdir(parents=True, exist_ok=True)

    log.info(
        "Stitching %d clips -> %s",
        len(valid),
        output_video_path.name,
    )
    try:
        _run_ffmpeg(ffmpeg_bin, [
            "-f", "concat",
            "-safe", "0",
            "-i", str(concat_file),
            "-c", "copy",
            str(output_video_path),
        ])
    except RuntimeError as exc:
        log.error("Stitch failed: %s", exc)
        return None

    if not output_video_path.exists() or output_video_path.stat().st_size == 0:
        log.error("Output video is empty after stitch")
        return None

    size_mb = output_video_path.stat().st_size / 1_048_576
    log.info("Stitched video: %s (%.1f MB)", output_video_path.name, size_mb)
    return output_video_path
