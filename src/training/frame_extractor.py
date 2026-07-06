"""
Extract still frames from video files for YOLO training dataset labeling.

Usage:
  python src/frame_extractor.py --source VIDEO_OR_DIR --output training/frames/ [options]

Options:
  --source PATH       Video file or directory of video files to extract from
  --output PATH       Directory to save extracted frames (default: training/frames/)
  --interval N        Extract one frame every N frames (default: 300 = ~10s at 30fps)
  --from-clips DIR    Extract frames from detection clips instead of raw video
  --random-empty N    Also extract N random frames from non-detection periods
  --max-frames N      Maximum total frames to extract (default: unlimited)
"""

from __future__ import annotations

import argparse
import logging
import random
import sys
from pathlib import Path

import cv2

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)


def extract_frames(
    video_path: Path,
    output_dir: Path,
    interval: int = 300,
    max_frames: int | None = None,
) -> int:
    """Extract every Nth frame from a video file. Returns count of frames saved."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        log.error("Cannot open video: %s", video_path)
        return 0

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    stem = video_path.stem

    log.info(
        "Extracting from %s (%.0f fps, %d total frames, interval=%d)",
        video_path.name, fps, total_frames, interval,
    )

    saved = 0
    frame_idx = 0

    try:
        while True:
            ret = cap.grab()
            if not ret:
                break

            if frame_idx % interval == 0:
                ret, frame = cap.retrieve()
                if not ret:
                    frame_idx += 1
                    continue

                timestamp_sec = frame_idx / fps
                filename = f"{stem}_{timestamp_sec:.1f}s.jpg"
                out_path = output_dir / filename
                cv2.imwrite(str(out_path), frame)
                saved += 1

                if saved % 50 == 0:
                    log.info("  Saved %d frames so far...", saved)

                if max_frames and saved >= max_frames:
                    log.info("  Reached max_frames limit (%d)", max_frames)
                    break

            frame_idx += 1
    finally:
        cap.release()

    log.info("Extracted %d frames from %s", saved, video_path.name)
    return saved


def extract_random_frames(
    video_path: Path,
    output_dir: Path,
    count: int,
    exclude_ranges: list[tuple[float, float]] | None = None,
) -> int:
    """Extract N random frames from a video, optionally avoiding time ranges."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        log.error("Cannot open video: %s", video_path)
        return 0

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration_sec = total_frames / fps
    stem = video_path.stem

    # Generate random timestamps, avoiding excluded ranges
    candidates = []
    for _ in range(count * 5):  # oversample to account for exclusions
        t = random.uniform(0, duration_sec)
        if exclude_ranges:
            in_excluded = any(start <= t <= end for start, end in exclude_ranges)
            if in_excluded:
                continue
        candidates.append(t)
        if len(candidates) >= count:
            break

    if not candidates:
        log.warning("No valid random timestamps found for %s", video_path.name)
        cap.release()
        return 0

    saved = 0
    for t in sorted(candidates):
        frame_num = int(t * fps)
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
        ret, frame = cap.read()
        if not ret:
            continue

        filename = f"{stem}_empty_{t:.1f}s.jpg"
        out_path = output_dir / filename
        cv2.imwrite(str(out_path), frame)
        saved += 1

    cap.release()
    log.info("Extracted %d random (empty) frames from %s", saved, video_path.name)
    return saved


def extract_frames_uniform(
    video_path: Path,
    output_dir: Path,
    n_frames: int,
) -> int:
    """Extract exactly n_frames evenly distributed across the full clip duration.

    Unlike extract_frames (which samples every Nth frame), this guarantees the
    same number of frames regardless of clip length — useful when clips vary
    from a few seconds to several minutes.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        log.error("Cannot open video: %s", video_path)
        return 0

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    stem = video_path.stem

    if total_frames <= 0:
        log.warning("Could not read frame count from %s", video_path.name)
        cap.release()
        return 0

    actual_n = min(n_frames, total_frames)
    # Evenly spaced indices across [0, total_frames)
    indices = [int(i * total_frames / actual_n) for i in range(actual_n)]

    log.info(
        "Extracting %d uniform frames from %s (%.0f fps, %d total frames)",
        actual_n, video_path.name, fps, total_frames,
    )

    saved = 0
    for frame_idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if not ret:
            continue
        timestamp_sec = frame_idx / fps
        filename = f"{stem}_{timestamp_sec:.1f}s.jpg"
        cv2.imwrite(str(output_dir / filename), frame)
        saved += 1

    cap.release()
    log.info("Extracted %d frames from %s", saved, video_path.name)
    return saved


def find_videos(path: Path) -> list[Path]:
    """Find all video files in a path (file or directory)."""
    extensions = {".mp4", ".avi", ".mkv", ".mov"}
    if path.is_file():
        return [path] if path.suffix.lower() in extensions else []
    if path.is_dir():
        videos = []
        for ext in extensions:
            videos.extend(path.glob(f"**/*{ext}"))
        return sorted(videos)
    return []


def main() -> int:
    p = argparse.ArgumentParser(description="Extract frames from video for YOLO training")
    p.add_argument("--source", required=True, help="Video file or directory of videos")
    p.add_argument("--output", default="training/frames", help="Output directory for frames")
    p.add_argument("--interval", type=int, default=900, help="Extract every Nth frame (default: 900 = ~30s at 30fps)")
    p.add_argument("--from-clips", default=None, help="Extract from clip directory instead of raw video")
    p.add_argument("--random-empty", type=int, default=0, help="Also extract N random empty frames per video")
    p.add_argument("--max-frames", type=int, default=None, help="Max frames to extract per video")
    p.add_argument("--frames-per-clip", type=int, default=None,
                   help="Extract exactly N frames evenly distributed across each clip's full duration "
                        "(good for clips of varying length; overrides --interval/--max-frames)")
    args = p.parse_args()

    source = Path(args.from_clips or args.source)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    videos = find_videos(source)
    if not videos:
        log.error("No video files found at: %s", source)
        return 1

    log.info("Found %d video file(s) to process", len(videos))

    total_saved = 0
    for video in videos:
        if args.frames_per_clip is not None:
            saved = extract_frames_uniform(video, output_dir, n_frames=args.frames_per_clip)
        else:
            saved = extract_frames(video, output_dir, interval=args.interval, max_frames=args.max_frames)
        total_saved += saved

        if args.random_empty > 0:
            total_saved += extract_random_frames(video, output_dir, count=args.random_empty)

    log.info("Done. Total frames extracted: %d -> %s", total_saved, output_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
