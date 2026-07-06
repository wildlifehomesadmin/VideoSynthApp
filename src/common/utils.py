import logging
import re
import time
from datetime import datetime
from pathlib import Path


def setup_logging(log_dir: Path, date_str: str, run_tag: str = "clip_detector") -> Path:
    """
    Configure logging to three sinks and announce where the log lives.

    Writes to:
      - a timestamped per-run file  <log_dir>/<run_tag>_<date>_<HHMMSS>.log  (history, never clobbered)
      - a stable pointer file       <log_dir>/latest.log                     (always the newest run)
      - the console (stdout)

    Prints a banner with the absolute log path + a copy-paste tail command so
    it's always obvious where to watch progress. Returns the per-run file path.
    """
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    stamp = datetime.now().strftime("%H%M%S")
    log_file = log_dir / f"{run_tag}_{date_str}_{stamp}.log"
    latest_file = log_dir / "latest.log"

    fmt = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    logging.basicConfig(
        level=logging.INFO,
        format=fmt,
        handlers=[
            logging.FileHandler(log_file, encoding="utf-8"),
            logging.FileHandler(latest_file, mode="w", encoding="utf-8"),  # newest run, well-known name
            logging.StreamHandler(),
        ],
    )

    # Loud, un-missable banner (plain print so it shows before/around log formatting).
    bar = "=" * 70
    print(bar, flush=True)
    print(f" LOG FILE : {log_file}", flush=True)
    print(f" LATEST   : {latest_file}  (always points at the newest run)", flush=True)
    print(f' FOLLOW   : Get-Content "{latest_file}" -Wait -Tail 30', flush=True)
    print(bar, flush=True)
    return log_file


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
