"""
Auto-labeling loop — mine YOLO training data from Claude's verdicts.

Reuses the judgment already written to the catalog to eliminate the manual
Roboflow false-positive loop:

  * YOLO fired + Claude says NO bird  -> save frame + an EMPTY YOLO label (.txt)
    = an automatic NEGATIVE. (A negative needs no box; the empty file IS the
    label. This is the entire current manual pain, now free.)
  * YOLO fired + Claude CONFIRMS bird -> re-run YOLO on the frame and keep its
    boxes as a POSITIVE label (class 0).

Output is staged YOLO-format image+label pairs under
`<data_root>/training/auto_labeled/<date>/<site>/` plus a summary.json. A human
glances at the summary, approves, and retrains with the existing train_model.py.
No Roboflow round-trip for the common (negative) case.

Scoped tight — it stages data and reports; it never retrains or deletes anything.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from pathlib import Path

import cv2

from ..common import catalog
from ..common.config import AppConfig, SiteConfig

log = logging.getLogger(__name__)

_FRAMES_PER_CLIP = 3   # frames mined per clip (kept small — this is training data, not judgment)


def _auto_label_root(cfg: AppConfig, date_str: str) -> Path:
    # data root = the parent of output_dir (e.g. .../VideoSynthApp_Data)
    return cfg.paths.output_dir.parent / "training" / "auto_labeled" / date_str


def _sample_frames(clip_path: Path, n: int) -> list["cv2.typing.MatLike"]:
    cap = cv2.VideoCapture(str(clip_path))
    if not cap.isOpened():
        return []
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    out = []
    try:
        if total <= 1:
            targets = [0]
        else:
            targets = sorted(set(
                min(round(i * (total - 1) / max(1, n - 1)), total - 1) for i in range(n)
            ))
        for idx in targets:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if ok and frame is not None:
                out.append(frame)
    finally:
        cap.release()
    return out


def _yolo_boxes(model, frame, target_set: set[int], conf_thresh: float) -> list[str]:
    """Return YOLO-format label lines (class 0) for detections above threshold."""
    res = model(frame, verbose=False)[0]
    lines: list[str] = []
    if res.boxes is None:
        return lines
    for box in res.boxes:
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        if cls_id in target_set and conf >= conf_thresh:
            x1, y1, x2, y2 = (float(v) for v in box.xyxyn[0])
            xc, yc = (x1 + x2) / 2, (y1 + y2) / 2
            w, h = x2 - x1, y2 - y1
            lines.append(f"0 {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")
    return lines


def run_autolabel_phase(
    cfg: AppConfig,
    conn: sqlite3.Connection,
    date_str: str,
    sites: list[SiteConfig],
    model=None,
) -> dict:
    """
    Mine training data for the given sites/date from existing judgments.
    `model` (loaded YOLO) is required for positive box generation; if None,
    positives are skipped (negatives still mined). Returns a summary dict.
    """
    if not cfg.autolabel.enabled:
        log.info("Auto-label disabled (autolabel.enabled=false); skipping")
        return {}

    jm = cfg.claude.judgment_model
    target_set = set(cfg.detection.target_classes)
    summary: dict = {"date": date_str, "neg_clips": 0, "neg_frames": 0,
                     "pos_clips": 0, "pos_frames": 0, "sites": {}}

    for site in sites:
        rows = catalog.get_judged_clips(conn, jm, site.output_slug, date_str)
        if not rows:
            continue
        site_dir = _auto_label_root(cfg, date_str) / site.output_slug
        s = {"neg_clips": 0, "neg_frames": 0, "pos_clips": 0, "pos_frames": 0}

        for row in rows:
            bird_present = row["bird_present"]
            if bird_present is None:
                continue
            clip_path = Path(row["file_path"])
            if not clip_path.exists():
                continue

            if not bird_present and cfg.autolabel.mine_negatives:
                frames = _sample_frames(clip_path, _FRAMES_PER_CLIP)
                if not frames:
                    continue
                site_dir.mkdir(parents=True, exist_ok=True)
                for i, frame in enumerate(frames):
                    stem = f"{clip_path.stem}_neg{i}"
                    cv2.imwrite(str(site_dir / f"{stem}.jpg"), frame)
                    (site_dir / f"{stem}.txt").write_text("", encoding="utf-8")  # empty = negative
                    s["neg_frames"] += 1
                s["neg_clips"] += 1

            elif bird_present and cfg.autolabel.mine_positives and model is not None:
                frames = _sample_frames(clip_path, _FRAMES_PER_CLIP)
                wrote_any = False
                for i, frame in enumerate(frames):
                    lines = _yolo_boxes(model, frame, target_set, cfg.detection.bird_confidence)
                    if not lines:
                        continue  # skip frames the model didn't fire on (avoid false-negative labels)
                    site_dir.mkdir(parents=True, exist_ok=True)
                    stem = f"{clip_path.stem}_pos{i}"
                    cv2.imwrite(str(site_dir / f"{stem}.jpg"), frame)
                    (site_dir / f"{stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
                    s["pos_frames"] += 1
                    wrote_any = True
                if wrote_any:
                    s["pos_clips"] += 1

        if any(s.values()):
            summary["sites"][site.output_slug] = s
            for k in ("neg_clips", "neg_frames", "pos_clips", "pos_frames"):
                summary[k] += s[k]

    # write summary.json
    if summary["sites"]:
        root = _auto_label_root(cfg, date_str)
        root.mkdir(parents=True, exist_ok=True)
        (root / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        log.info("Auto-label: %d neg frames, %d pos frames staged -> %s",
                 summary["neg_frames"], summary["pos_frames"], root)
    else:
        log.info("Auto-label: nothing to mine for %s", date_str)
    return summary
