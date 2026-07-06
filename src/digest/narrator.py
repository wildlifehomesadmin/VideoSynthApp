"""
Generate a nature-documentary narration script from detection events
using the Claude API.
"""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path

import anthropic

from ..clip_detector.clip_extractor import ExtractedClip
from ..common.config import ClaudeConfig

log = logging.getLogger(__name__)

_MAX_TIMELINE_EVENTS = 150

_SYSTEM_PROMPT = (
    "You are a warm, engaging nature documentary narrator. "
    "You write vivid, accessible scripts suitable for a YouTube audience "
    "interested in garden wildlife. Your tone is curious and enthusiastic "
    "without being over-the-top. You refer to animals with personality and "
    "notice interesting patterns in their behaviour."
)


def _confidence_tier(conf: float) -> str:
    if conf >= 0.75:
        return "high"
    if conf >= 0.50:
        return "medium"
    return "low"


def _build_timeline(clips: list[ExtractedClip]) -> str:
    """Build a human-readable event timeline from clips."""
    lines: list[str] = []
    for clip in clips:
        abs_start_ms = clip.epoch_start_ms + int(clip.window.start_sec * 1000)
        dt = datetime.fromtimestamp(abs_start_ms / 1000).strftime("%H:%M:%S")
        species = ", ".join(clip.window.classes_seen) or "unknown"
        tier = _confidence_tier(clip.window.max_confidence)
        dur = int(clip.window.duration_sec)
        lines.append(
            f"{dt} - {species} detected ({tier} confidence) "
            f"on camera '{clip.camera_label}', {dur}s clip"
        )

    total = len(lines)
    if total > _MAX_TIMELINE_EVENTS:
        shown = lines[:_MAX_TIMELINE_EVENTS]
        remaining = total - _MAX_TIMELINE_EVENTS
        shown.append(f"... and {remaining} additional detection events")
        return "\n".join(shown)

    return "\n".join(lines)


def generate_site_narration(
    claude_config: ClaudeConfig,
    site_name: str,
    date_str: str,
    clips: list[ExtractedClip],
) -> str:
    """
    Call the Claude API to generate a narration script for a site's daily highlights.
    Returns the narration text.
    """
    if not clips:
        return (
            f"No wildlife activity was detected at {site_name} on {date_str}. "
            "The cameras were running but nothing triggered a detection event today."
        )

    timeline = _build_timeline(clips)
    total_clips = len(clips)
    total_duration = sum(c.window.duration_sec for c in clips)
    species_all = sorted({s for c in clips for s in c.window.classes_seen})

    user_prompt = (
        f"Site: {site_name}\n"
        f"Date: {date_str}\n"
        f"Total clips: {total_clips} (combined {int(total_duration)}s of wildlife footage)\n"
        f"Species detected: {', '.join(species_all) if species_all else 'unknown'}\n\n"
        f"Event timeline:\n{timeline}\n\n"
        "Write a 2-3 paragraph narration script that could be read aloud over this footage. "
        "Note interesting patterns such as: early morning or evening activity, "
        "animals appearing on multiple cameras simultaneously, repeated visits, "
        "or quiet versus busy periods. Keep it under 300 words."
    )

    log.info("Requesting narration from Claude for site '%s' (%d clips)", site_name, total_clips)
    client = anthropic.Anthropic(api_key=claude_config.api_key)

    try:
        message = client.messages.create(
            model=claude_config.model,
            max_tokens=claude_config.max_tokens,
            system=_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_prompt}],
        )
        narration = message.content[0].text
        log.info("Narration generated (%d chars)", len(narration))
        return narration
    except anthropic.APIError as exc:
        log.error("Claude API error: %s", exc)
        return (
            f"Narration unavailable for {site_name} on {date_str} due to an API error.\n\n"
            f"Event summary: {total_clips} clips captured, species: {', '.join(species_all)}."
        )


def save_script(narration: str, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(narration, encoding="utf-8")
    log.info("Narration script saved: %s", output_path.name)
