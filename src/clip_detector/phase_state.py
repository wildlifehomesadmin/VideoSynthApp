"""
Per-box nesting phase / cycle state (see docs/content_pipeline_design.md).

Two jobs:
  1. resolve_detection_mode() — turn `detection_mode: auto` into arrivals/activity
     based on the box's current nesting phase.
  2. update_phase_state() — a first-pass heuristic that rolls a day's Claude
     judgments into the box's `current_phase`.

The full generalized change/outcome model (timing anomalies + observation
correlation, human-owned outcomes) is future work. `cycles.outcome` is always
human-owned and is never written here.
"""

from __future__ import annotations

import logging
import sqlite3

from ..common import catalog
from ..common.config import AppConfig, SiteConfig

log = logging.getLogger(__name__)

# Phases where the nest is occupied enough that 'presence' is uninformative and
# the 'activity' (change-detection) path should be used.
ACTIVITY_PHASES: frozenset[str] = frozenset({
    "cup_shaping", "laying", "incubation", "hatching", "nestlings", "fledging",
})

# Minimum judged clips agreeing on a phase before we move the box into it
# (avoids flipping the box's phase on one noisy judgment).
_MIN_AGREEING_CLIPS = 3


def resolve_detection_mode(mode: str, conn: sqlite3.Connection, site_slug: str) -> str:
    """
    Resolve an effective 'arrivals' | 'activity' from a configured mode.
    `auto` picks from the box's current phase (defaults to 'arrivals' until the
    box is known to be occupied — the safe presence path).
    """
    if mode in ("arrivals", "activity"):
        return mode
    cyc = catalog.get_cycle(conn, site_slug)
    phase = cyc["current_phase"] if cyc else "unknown"
    return "activity" if phase in ACTIVITY_PHASES else "arrivals"


def update_phase_state(
    cfg: AppConfig,
    conn: sqlite3.Connection,
    date_str: str,
    sites: list[SiteConfig],
) -> None:
    """
    First-pass phase updater: for each site, take the modal `suggested_phase`
    among the day's judged clips that actually contained a bird, and if enough
    clips agree, advance the box's `current_phase`.
    """
    model = cfg.claude.judgment_model
    for site in sites:
        rows = conn.execute(
            "SELECT t.suggested_phase AS phase, COUNT(*) AS n "
            "FROM clips c JOIN tags t ON t.clip_id = c.id AND t.model = ? "
            "WHERE c.site = ? AND c.date = ? AND t.bird_present = 1 "
            "  AND t.suggested_phase IS NOT NULL AND t.suggested_phase != 'unknown' "
            "GROUP BY t.suggested_phase ORDER BY n DESC",
            (model, site.output_slug, date_str),
        ).fetchall()
        if not rows:
            continue
        top = rows[0]
        if int(top["n"]) < _MIN_AGREEING_CLIPS:
            continue

        cyc = catalog.get_cycle(conn, site.output_slug)
        current = cyc["current_phase"] if cyc else "unknown"
        new_phase = top["phase"]
        if new_phase != current:
            catalog.upsert_cycle(
                conn, site.output_slug,
                current_phase=new_phase, phase_entered_date=date_str,
            )
            log.info("Phase update '%s': %s -> %s (%d clips agree)",
                     site.name, current, new_phase, int(top["n"]))
