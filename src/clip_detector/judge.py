"""
Claude Vision judgment layer — the JUDGE (see docs/architecture.md).

For each candidate clip YOLO flagged, sample a few downscaled frames and ask a
vision model *what* is happening: species, behavior, quality, egg/chick count,
notable observations, and which nesting phase it suggests. Results are written
back to the catalog (`tags` + `observations`).

Runs as Phase 2.7 of the Clip Detector, or standalone via `python -m
src.clip_detector.judge`. Billing is Anthropic API pay-per-token (NOT Max).
Default model is Haiku 4.5; escalate `notable` clips to a stronger model later.

Current implementation uses live (synchronous) calls. The Batches API (50% off,
async ≤24h) is a planned optimization — see build_plan.md.
"""

from __future__ import annotations

import base64
import logging
import sqlite3
from pathlib import Path

import anthropic
import cv2

from ..common import catalog
from ..common.config import AppConfig, ClaudeConfig, JudgmentConfig, SiteConfig
from ..common.catalog import OBSERVATION_TAGS, PHASES

log = logging.getLogger(__name__)

# Rough $/1M tokens (input, output). Used only for the daily cost cap + estimate.
# Unknown models fall back to the most expensive tier so the cap stays conservative.
_PRICE_PER_MTOK: dict[str, tuple[float, float]] = {
    "claude-haiku-4-5": (1.0, 5.0),
    "claude-sonnet-4-6": (3.0, 15.0),
    "claude-opus-4-8": (5.0, 25.0),
    "claude-opus-4-7": (5.0, 25.0),
}
_FALLBACK_PRICE = (5.0, 25.0)


_SYSTEM = (
    "You are a wildlife nest-box video analyst. You are shown a few still frames "
    "sampled in order across ONE short clip from a single nest-box camera. Judge "
    "what is happening in the clip as a whole. Be conservative: if no real bird is "
    "clearly visible (e.g. it's a shadow, an insect, a sunlit spot, or an empty "
    "nest), say bird_present is false. Only report observations you can actually see."
)

_JUDGE_TOOL = {
    "name": "record_judgment",
    "description": "Record the structured wildlife judgment for this nest-box clip.",
    "input_schema": {
        "type": "object",
        "properties": {
            "bird_present": {
                "type": "boolean",
                "description": "Is a real bird actually visible in any frame? False for shadows/insects/sunlight/empty nest.",
            },
            "species": {
                "type": "string",
                "description": "Best-guess species (e.g. eastern_bluebird, tree_swallow, house_wren, nuthatch) or 'unknown' or 'none'.",
            },
            "behavior": {
                "type": "string",
                "description": "Dominant behavior: feeding, nest_building, cup_shaping, incubating, arriving, departing, hatching, fledging, resting, or none.",
            },
            "quality_score": {
                "type": "number",
                "description": "0.0-1.0 how visually clear and interesting this clip is (lighting, framing, action).",
            },
            "notable": {
                "type": "boolean",
                "description": "True if this is an unusual or story-worthy moment (first egg, hatch, predator, fledge, etc.).",
            },
            "description": {
                "type": "string",
                "description": "One sentence describing what happens in the clip.",
            },
            "observations": {
                "type": "array",
                "items": {"type": "string", "enum": sorted(OBSERVATION_TAGS)},
                "description": "Zero or more controlled-vocabulary observations that are clearly visible.",
            },
            "suggested_phase": {
                "type": "string",
                "enum": list(PHASES),
                "description": "Nesting phase this clip is most consistent with.",
            },
            "egg_count": {
                "type": "integer",
                "description": "Eggs clearly visible (0 if none/not visible).",
            },
            "chick_count": {
                "type": "integer",
                "description": "Chicks clearly visible (0 if none/not visible).",
            },
        },
        "required": [
            "bird_present", "species", "behavior", "quality_score",
            "notable", "description", "observations", "suggested_phase",
        ],
    },
}


# ---------------------------------------------------------------------------
# Frame sampling (in-memory, downscaled — no temp files)
# ---------------------------------------------------------------------------

def grab_downscaled_frames(clip_path: Path, n_frames: int, max_px: int) -> list[bytes]:
    """
    Sample `n_frames` evenly across the clip, downscale the longest edge to
    `max_px`, return JPEG bytes. Empty list if the clip can't be read.
    """
    cap = cv2.VideoCapture(str(clip_path))
    if not cap.isOpened():
        log.warning("judge: cannot open clip %s", clip_path)
        return []
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames: list[bytes] = []
    try:
        if total <= 1:
            targets = [0]
        else:
            targets = [round(i * (total - 1) / max(1, n_frames - 1)) for i in range(n_frames)]
            targets = sorted(set(min(t, total - 1) for t in targets))
        for idx in targets:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            h, w = frame.shape[:2]
            longest = max(h, w)
            if longest > max_px:
                scale = max_px / longest
                frame = cv2.resize(frame, (int(w * scale), int(h * scale)))
            ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
            if ok:
                frames.append(buf.tobytes())
    finally:
        cap.release()
    return frames


def _phase_context(conn: sqlite3.Connection, site: SiteConfig) -> str:
    cyc = catalog.get_cycle(conn, site.output_slug)
    phase = cyc["current_phase"] if cyc else "unknown"
    species = ", ".join(site.species) if site.species else "unknown"
    return (
        f"Nest box: {site.name}. Likely species at this box: {species}. "
        f"Current nesting phase (best estimate so far): {phase}. "
        f"Use this context, but report only what you actually see."
    )


# ---------------------------------------------------------------------------
# Single-clip judgment
# ---------------------------------------------------------------------------

def judge_clip(
    client: anthropic.Anthropic,
    claude_cfg: ClaudeConfig,
    jud_cfg: JudgmentConfig,
    clip_path: Path,
    phase_context: str,
) -> tuple[dict | None, tuple[int, int]]:
    """
    Judge one clip. Returns (result_dict_or_None, (input_tokens, output_tokens)).
    """
    frames = grab_downscaled_frames(clip_path, jud_cfg.frames_per_clip, jud_cfg.frame_downscale_px)
    if not frames:
        return None, (0, 0)

    content: list[dict] = [
        {
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": "image/jpeg",
                "data": base64.b64encode(f).decode("ascii"),
            },
        }
        for f in frames
    ]
    content.append({
        "type": "text",
        "text": (
            f"{phase_context}\n\n"
            f"These {len(frames)} frames are in chronological order across one short clip. "
            "Call record_judgment with your assessment."
        ),
    })

    msg = client.messages.create(
        model=claude_cfg.judgment_model,
        max_tokens=1024,
        system=_SYSTEM,
        tools=[_JUDGE_TOOL],
        tool_choice={"type": "tool", "name": "record_judgment"},
        messages=[{"role": "user", "content": content}],
    )
    usage = (getattr(msg.usage, "input_tokens", 0) or 0,
             getattr(msg.usage, "output_tokens", 0) or 0)
    for block in msg.content:
        if block.type == "tool_use" and block.name == "record_judgment":
            return dict(block.input), usage
    return None, usage


# ---------------------------------------------------------------------------
# Cost helpers
# ---------------------------------------------------------------------------

def _cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    pin, pout = _PRICE_PER_MTOK.get(model, _FALLBACK_PRICE)
    return input_tokens / 1e6 * pin + output_tokens / 1e6 * pout


def estimate_cost_per_clip(claude_cfg: ClaudeConfig, jud_cfg: JudgmentConfig) -> float:
    """Rough $/clip for --estimate-cost (before any API call)."""
    img_tokens = int((jud_cfg.frame_downscale_px ** 2) / 750)   # square upper bound
    input_tokens = jud_cfg.frames_per_clip * img_tokens + 300    # + prompt
    output_tokens = 150
    cost = _cost_usd(claude_cfg.judgment_model, input_tokens, output_tokens)
    if claude_cfg.use_batches:
        cost *= 0.5
    return cost


# ---------------------------------------------------------------------------
# Phase orchestration
# ---------------------------------------------------------------------------

def run_judgment_phase(
    cfg: AppConfig,
    conn: sqlite3.Connection,
    date_str: str,
    sites: list[SiteConfig],
) -> int:
    """
    Judge all unjudged clips for the given sites/date. Idempotent (skips clips
    already judged by this model). Honors per-box `max_clips_per_run`,
    per-site `judgment_enabled`, and the global `daily_cost_cap_usd`.
    Returns the number of clips judged.
    """
    if not cfg.judgment.enabled:
        log.info("Judgment disabled (judgment.enabled=false); skipping")
        return 0

    model = cfg.claude.judgment_model
    client = anthropic.Anthropic(api_key=cfg.claude.api_key)
    cap = cfg.claude.daily_cost_cap_usd or 0.0
    per_box_limit = cfg.judgment.max_clips_per_run or None

    running_cost = 0.0
    judged = 0
    for site in sites:
        if not site.judgment_enabled:
            continue
        rows = catalog.get_unjudged_clips(
            conn, model, site=site.output_slug, date=date_str, limit=per_box_limit
        )
        if not rows:
            continue
        phase_ctx = _phase_context(conn, site)
        log.info("Judging %d clip(s) for '%s'...", len(rows), site.name)
        for row in rows:
            if cap and running_cost >= cap:
                log.warning("Daily cost cap $%.2f reached — stopping judgment (%.2f spent)", cap, running_cost)
                return judged
            clip_path = Path(row["file_path"])
            if not clip_path.exists():
                log.warning("judge: clip file missing, skipping: %s", clip_path)
                continue
            try:
                result, (itok, otok) = judge_clip(client, cfg.claude, cfg.judgment, clip_path, phase_ctx)
            except anthropic.APIError as exc:
                log.error("judge: API error on clip %s: %s", clip_path.name, exc)
                continue
            except Exception as exc:  # noqa: BLE001 - one bad clip shouldn't abort the phase
                log.error("judge: unexpected error on clip %s: %s", clip_path.name, exc)
                continue
            running_cost += _cost_usd(model, itok, otok) * (0.5 if cfg.claude.use_batches else 1.0)
            if not result:
                continue
            catalog.upsert_tag(
                conn, int(row["id"]), model=model,
                bird_present=result.get("bird_present"),
                species=result.get("species"),
                behavior=result.get("behavior"),
                quality_score=result.get("quality_score"),
                notable=bool(result.get("notable", False)),
                description=result.get("description"),
                suggested_phase=result.get("suggested_phase"),
                egg_count=result.get("egg_count"),
                chick_count=result.get("chick_count"),
            )
            for obs in (result.get("observations") or []):
                catalog.add_observation(conn, int(row["id"]), obs)
            judged += 1

    log.info("Judgment complete: %d clip(s) judged, ~$%.3f spent", judged, running_cost)
    return judged
