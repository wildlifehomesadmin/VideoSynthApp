"""
SQLite catalog — the shared seam between the two pipeline loops.

The Clip Detector (nightly) writes clips/tags/observations/cycles; the Video
Producer (triggered) reads them and writes episodes. The whole database lives in
one file (see config `catalog.db_path`), opened via stdlib sqlite3 in WAL mode so
the rare cross-loop overlap is safe.

All writes are idempotent: re-running a date must not duplicate rows. The natural
key for a clip is (site, camera, abs_start_ms).
"""

from __future__ import annotations

import logging
import sqlite3
from pathlib import Path
from typing import Any, Iterable

log = logging.getLogger(__name__)

# Controlled vocabulary for the `observations` table. The judge may only emit
# these tags; anything else is dropped (keeps the data queryable + stable).
OBSERVATION_TAGS: frozenset[str] = frozenset({
    "wren_present",
    "predator_at_entrance",
    "shells_carried",
    "human_intervention",
    "hole_peeking",
    "feeding",
    "nest_building",
    "cup_shaping",
    "egg_visible",
    "chick_visible",
    "fecal_sac_removal",
    "empty_nest",
})

# Nesting-cycle phases (see docs/content_pipeline_design.md). `unknown` until the
# phase_state machine has enough signal.
PHASES: tuple[str, ...] = (
    "unknown", "prospecting", "building", "cup_shaping", "laying",
    "incubation", "hatching", "nestlings", "fledging", "empty",
)

# Human-owned cycle outcomes. The judge only ever writes `suggested_outcome`.
OUTCOMES: tuple[str, ...] = (
    "unknown", "fledged", "abandoned", "predated",
    "failed_to_hatch", "human_removed",
)


_SCHEMA = """
CREATE TABLE IF NOT EXISTS clips (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    site          TEXT NOT NULL,
    camera        TEXT NOT NULL,
    date          TEXT NOT NULL,
    abs_start_ms  INTEGER NOT NULL,
    abs_end_ms    INTEGER NOT NULL,
    duration_sec  REAL NOT NULL,
    trigger_type  TEXT NOT NULL DEFAULT 'presence',
    max_conf      REAL,
    count_start   INTEGER DEFAULT 0,
    count_end     INTEGER DEFAULT 0,
    motion_peak   REAL DEFAULT 0.0,
    audio_peak    REAL DEFAULT 0.0,
    file_path     TEXT NOT NULL,
    posting_state TEXT NOT NULL DEFAULT 'new',     -- new | selected | used | posted | rejected
    episode_id    INTEGER REFERENCES episodes(id) ON DELETE SET NULL,
    created_at    TEXT NOT NULL DEFAULT (datetime('now')),
    UNIQUE(site, camera, abs_start_ms)             -- idempotency key
);
CREATE INDEX IF NOT EXISTS idx_clips_site_date ON clips(site, date);
CREATE INDEX IF NOT EXISTS idx_clips_posting   ON clips(posting_state);

CREATE TABLE IF NOT EXISTS tags (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    clip_id       INTEGER NOT NULL REFERENCES clips(id) ON DELETE CASCADE,
    bird_present  INTEGER,
    species       TEXT,
    behavior      TEXT,
    quality_score REAL,
    notable       INTEGER DEFAULT 0,
    description   TEXT,
    suggested_phase TEXT,
    egg_count     INTEGER,
    chick_count   INTEGER,
    model         TEXT,
    judged_at     TEXT NOT NULL DEFAULT (datetime('now')),
    UNIQUE(clip_id, model)                          -- one judgment per clip per model; re-judge replaces
);

CREATE TABLE IF NOT EXISTS cycles (
    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    site               TEXT NOT NULL,
    current_phase      TEXT NOT NULL DEFAULT 'unknown',
    phase_entered_date TEXT,
    outcome            TEXT NOT NULL DEFAULT 'unknown',   -- HUMAN-owned
    suggested_outcome  TEXT,
    confidence         REAL,
    updated_at         TEXT NOT NULL DEFAULT (datetime('now')),
    UNIQUE(site)                                          -- one active cycle row per box (v1)
);

CREATE TABLE IF NOT EXISTS observations (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    clip_id       INTEGER NOT NULL REFERENCES clips(id) ON DELETE CASCADE,
    timestamp_sec REAL,
    tag           TEXT NOT NULL,
    confidence    REAL,
    created_at    TEXT NOT NULL DEFAULT (datetime('now')),
    UNIQUE(clip_id, tag, timestamp_sec)
);

CREATE TABLE IF NOT EXISTS episodes (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    site          TEXT NOT NULL,
    title         TEXT,
    kind          TEXT DEFAULT 'episode',           -- episode | short
    state         TEXT NOT NULL DEFAULT 'draft',    -- draft | staged | published
    created_at    TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS episode_clips (
    episode_id  INTEGER NOT NULL REFERENCES episodes(id) ON DELETE CASCADE,
    clip_id     INTEGER NOT NULL REFERENCES clips(id) ON DELETE CASCADE,
    seq         INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY(episode_id, clip_id)
);
"""


# ---------------------------------------------------------------------------
# Connection / schema
# ---------------------------------------------------------------------------

def connect(db_path: str | Path) -> sqlite3.Connection:
    """Open (creating parent dirs if needed) the catalog with sane pragmas."""
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    return conn


def init_db(conn: sqlite3.Connection) -> None:
    """Create all tables/indexes if they don't exist (idempotent)."""
    conn.executescript(_SCHEMA)
    conn.commit()


# ---------------------------------------------------------------------------
# clips
# ---------------------------------------------------------------------------

def upsert_clip(
    conn: sqlite3.Connection,
    *,
    site: str,
    camera: str,
    date: str,
    abs_start_ms: int,
    abs_end_ms: int,
    duration_sec: float,
    trigger_type: str = "presence",
    max_conf: float | None = None,
    count_start: int = 0,
    count_end: int = 0,
    motion_peak: float = 0.0,
    audio_peak: float = 0.0,
    file_path: str = "",
) -> int:
    """
    Insert a clip, or update the signal columns if (site, camera, abs_start_ms)
    already exists. Returns the clip id. Never touches posting_state/episode_id
    on conflict (those are owned by the producer).
    """
    conn.execute(
        """
        INSERT INTO clips
            (site, camera, date, abs_start_ms, abs_end_ms, duration_sec,
             trigger_type, max_conf, count_start, count_end, motion_peak,
             audio_peak, file_path)
        VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)
        ON CONFLICT(site, camera, abs_start_ms) DO UPDATE SET
            abs_end_ms   = excluded.abs_end_ms,
            duration_sec = excluded.duration_sec,
            trigger_type = excluded.trigger_type,
            max_conf     = excluded.max_conf,
            count_start  = excluded.count_start,
            count_end    = excluded.count_end,
            motion_peak  = excluded.motion_peak,
            audio_peak   = excluded.audio_peak,
            file_path    = excluded.file_path
        """,
        (site, camera, date, abs_start_ms, abs_end_ms, duration_sec,
         trigger_type, max_conf, count_start, count_end, motion_peak,
         audio_peak, file_path),
    )
    row = conn.execute(
        "SELECT id FROM clips WHERE site=? AND camera=? AND abs_start_ms=?",
        (site, camera, abs_start_ms),
    ).fetchone()
    conn.commit()
    return int(row["id"])


def update_clip_path(conn: sqlite3.Connection, clip_id: int, file_path: str) -> None:
    """Point a clip row at its final on-disk location (after the move to library)."""
    conn.execute("UPDATE clips SET file_path=? WHERE id=?", (str(file_path), clip_id))
    conn.commit()


def clips_for_site_date(conn: sqlite3.Connection, site: str, date: str) -> list[sqlite3.Row]:
    return conn.execute(
        "SELECT * FROM clips WHERE site=? AND date=? ORDER BY abs_start_ms",
        (site, date),
    ).fetchall()


# ---------------------------------------------------------------------------
# tags (judgment) + observations
# ---------------------------------------------------------------------------

def upsert_tag(
    conn: sqlite3.Connection,
    clip_id: int,
    *,
    model: str,
    bird_present: bool | None = None,
    species: str | None = None,
    behavior: str | None = None,
    quality_score: float | None = None,
    notable: bool = False,
    description: str | None = None,
    suggested_phase: str | None = None,
    egg_count: int | None = None,
    chick_count: int | None = None,
) -> None:
    """Write (or replace) the judgment for a clip from a given model."""
    conn.execute(
        """
        INSERT INTO tags
            (clip_id, bird_present, species, behavior, quality_score, notable,
             description, suggested_phase, egg_count, chick_count, model)
        VALUES (?,?,?,?,?,?,?,?,?,?,?)
        ON CONFLICT(clip_id, model) DO UPDATE SET
            bird_present   = excluded.bird_present,
            species        = excluded.species,
            behavior       = excluded.behavior,
            quality_score  = excluded.quality_score,
            notable        = excluded.notable,
            description    = excluded.description,
            suggested_phase= excluded.suggested_phase,
            egg_count      = excluded.egg_count,
            chick_count    = excluded.chick_count,
            judged_at      = datetime('now')
        """,
        (clip_id, None if bird_present is None else int(bool(bird_present)),
         species, behavior, quality_score, int(bool(notable)), description,
         suggested_phase, egg_count, chick_count, model),
    )
    conn.commit()


def get_judged_clips(
    conn: sqlite3.Connection, model: str, site: str, date: str
) -> list[sqlite3.Row]:
    """Clips (for site/date) that have a judgment from `model`, with the judgment joined."""
    return conn.execute(
        "SELECT c.id, c.site, c.file_path, t.bird_present, t.species, t.notable, "
        "t.quality_score "
        "FROM clips c JOIN tags t ON t.clip_id = c.id AND t.model = ? "
        "WHERE c.site = ? AND c.date = ? ORDER BY c.abs_start_ms",
        (model, site, date),
    ).fetchall()


def add_observation(
    conn: sqlite3.Connection,
    clip_id: int,
    tag: str,
    *,
    timestamp_sec: float | None = None,
    confidence: float | None = None,
) -> bool:
    """
    Record a controlled-vocab observation on a clip. Returns False (and logs)
    if the tag is not in OBSERVATION_TAGS. Idempotent (INSERT OR IGNORE).
    """
    if tag not in OBSERVATION_TAGS:
        log.warning("Ignoring unknown observation tag %r (clip %d)", tag, clip_id)
        return False
    conn.execute(
        "INSERT OR IGNORE INTO observations (clip_id, timestamp_sec, tag, confidence) "
        "VALUES (?,?,?,?)",
        (clip_id, timestamp_sec, tag, confidence),
    )
    conn.commit()
    return True


def get_unjudged_clips(
    conn: sqlite3.Connection,
    model: str,
    *,
    site: str | None = None,
    date: str | None = None,
    limit: int | None = None,
) -> list[sqlite3.Row]:
    """Clips with no `tags` row for the given model (optionally scoped by site/date)."""
    sql = (
        "SELECT c.* FROM clips c "
        "LEFT JOIN tags t ON t.clip_id = c.id AND t.model = ? "
        "WHERE t.id IS NULL"
    )
    params: list[Any] = [model]
    if site is not None:
        sql += " AND c.site = ?"
        params.append(site)
    if date is not None:
        sql += " AND c.date = ?"
        params.append(date)
    sql += " ORDER BY c.site, c.abs_start_ms"
    if limit is not None:
        sql += " LIMIT ?"
        params.append(limit)
    return conn.execute(sql, params).fetchall()


# ---------------------------------------------------------------------------
# cycles (per-box nesting state)
# ---------------------------------------------------------------------------

def upsert_cycle(conn: sqlite3.Connection, site: str, **fields: Any) -> None:
    """
    Create or update the box's cycle row. Only the provided fields are written;
    `outcome` is human-owned and should normally NOT be passed by the pipeline
    (use `suggested_outcome` instead).
    """
    allowed = {
        "current_phase", "phase_entered_date", "outcome",
        "suggested_outcome", "confidence",
    }
    sets = {k: v for k, v in fields.items() if k in allowed}
    cols = ", ".join(sets.keys())
    placeholders = ", ".join("?" for _ in sets)
    updates = ", ".join(f"{k}=excluded.{k}" for k in sets)
    updates = f"{updates}, updated_at=datetime('now')" if updates else "updated_at=datetime('now')"
    conn.execute(
        f"INSERT INTO cycles (site{', ' + cols if cols else ''}) "
        f"VALUES (?{', ' + placeholders if placeholders else ''}) "
        f"ON CONFLICT(site) DO UPDATE SET {updates}",
        [site, *sets.values()],
    )
    conn.commit()


def get_cycle(conn: sqlite3.Connection, site: str) -> sqlite3.Row | None:
    return conn.execute("SELECT * FROM cycles WHERE site=?", (site,)).fetchone()


# ---------------------------------------------------------------------------
# convenience
# ---------------------------------------------------------------------------

def counts_by_trigger(conn: sqlite3.Connection, site: str, date: str) -> dict[str, int]:
    """{trigger_type: n} for a site/day — handy for verification and --estimate-cost."""
    rows = conn.execute(
        "SELECT trigger_type, COUNT(*) AS n FROM clips WHERE site=? AND date=? "
        "GROUP BY trigger_type",
        (site, date),
    ).fetchall()
    return {r["trigger_type"]: int(r["n"]) for r in rows}
