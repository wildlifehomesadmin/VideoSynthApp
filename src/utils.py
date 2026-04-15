import logging
import re
import time
from pathlib import Path


def setup_logging(log_dir: Path, date_str: str) -> None:
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / f"videosynthapp_{date_str}.log"

    fmt = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    logging.basicConfig(
        level=logging.INFO,
        format=fmt,
        handlers=[
            logging.FileHandler(log_file, encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )


def date_epoch_ms_range(date_str: str) -> tuple[int, int]:
    """Return epoch ms for the full local calendar day given as YYYY-MM-DD."""
    from datetime import date, datetime, time as dtime
    d = date.fromisoformat(date_str)
    start_dt = datetime.combine(d, dtime.min)   # 00:00:00.000
    end_dt = datetime.combine(d, dtime.max)     # 23:59:59.999999
    start_ms = int(start_dt.timestamp() * 1000)
    end_ms = int(end_dt.timestamp() * 1000)
    return start_ms, end_ms


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def safe_filename(s: str) -> str:
    return re.sub(r'[\\/:*?"<>|]', "_", s)


def format_duration(seconds: float) -> str:
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}h {m}m {s}s"
    if m:
        return f"{m}m {s}s"
    return f"{s}s"
