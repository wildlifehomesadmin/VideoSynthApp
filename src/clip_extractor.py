"""
Extract video clips using ffmpeg subprocess calls.
"""

from __future__ import annotations

import logging
import subprocess
from dataclasses import dataclass
from pathlib import Path

from .detector import ClipWindow

log = logging.getLogger(__name__)


@dataclass
class ExtractedClip:
    path: Path
    window: ClipWindow
    camera_label: str
    epoch_start_ms: int  # Epoch ms of the first frame of the source video


def _run_ffmpeg(ffmpeg_bin: str, args: list[str]) -> None:
    cmd = [ffmpeg_bin, "-y"] + args
    log.debug("ffmpeg: %s", " ".join(cmd))
    result = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if result.returncode != 0:
        stderr = result.stderr.decode(errors="replace").strip()
        raise RuntimeError(f"ffmpeg failed (exit {result.returncode}): {stderr[-500:]}")


def extract_clip(
    ffmpeg_bin: str,
    source_video: Path,
    window: ClipWindow,
    output_path: Path,
) -> None:
    """Extract a single clip from source_video using -ss / -t seek flags."""
    duration = window.end_sec - window.start_sec
    _run_ffmpeg(ffmpeg_bin, [
        "-ss", f"{window.start_sec:.3f}",
        "-i", str(source_video),
        "-t", f"{duration:.3f}",
        "-c", "copy",
        str(output_path),
    ])


def extract_all_clips(
    ffmpeg_bin: str,
    source_video: Path,
    windows: list[ClipWindow],
    output_dir: Path,
    camera_label: str,
    epoch_start_ms: int,
) -> list[ExtractedClip]:
    """
    Extract all clip windows from a single camera's video file.
    Returns list of ExtractedClip objects for clips that succeeded.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    results: list[ExtractedClip] = []

    for i, window in enumerate(windows):
        safe_label = camera_label.replace(" ", "_")
        filename = f"{safe_label}_{window.start_sec:.1f}s_clip{i:04d}.mp4"
        out_path = output_dir / filename

        try:
            extract_clip(ffmpeg_bin, source_video, window, out_path)
            if out_path.exists() and out_path.stat().st_size > 0:
                results.append(ExtractedClip(
                    path=out_path,
                    window=window,
                    camera_label=camera_label,
                    epoch_start_ms=epoch_start_ms,
                ))
                log.info(
                    "Extracted clip %d/%d: %s (%.1fs-%.1fs, %s)",
                    i + 1,
                    len(windows),
                    filename,
                    window.start_sec,
                    window.end_sec,
                    ", ".join(window.classes_seen),
                )
            else:
                log.warning("Clip %s is empty after extraction, skipping", filename)
        except RuntimeError as exc:
            log.error("Failed to extract clip %s: %s", filename, exc)

    log.info(
        "Extracted %d/%d clips for camera '%s'",
        len(results),
        len(windows),
        camera_label,
    )
    return results
