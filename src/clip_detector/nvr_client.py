"""
UniFi Protect REST API client.

Two authentication modes are used:
- Integration API (v1): API key via X-API-KEY header.
  Used for: camera list, metadata.
  Base: https://{host}/proxy/protect/integration/v1

- Legacy API: Cookie-based session (username/password login).
  Used for: video export/download.
  Base: https://{host}/proxy/protect/api
  Login: POST https://{host}/api/auth/login -> TOKEN cookie
"""

from __future__ import annotations

import logging
import shutil
import subprocess
import threading
import time
from pathlib import Path

import requests
import urllib3

from ..common.config import NVRConfig

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

log = logging.getLogger(__name__)

_CHUNK_SIZE = 8 * 1024 * 1024  # 8 MB
_MAX_RETRIES = 3
_RETRY_BASE_DELAY = 5  # seconds

# Cached auth credentials (token + csrf) so we only log in once per process run
_auth_cache: dict[str, tuple[str, str]] = {}  # host -> (TOKEN value, CSRF token)
_login_lock = threading.Lock()  # prevents concurrent login attempts


def _integration_base(config: NVRConfig) -> str:
    return f"https://{config.host}/proxy/protect/integration/v1"


def _legacy_base(config: NVRConfig) -> str:
    return f"https://{config.host}/proxy/protect/api"


def _api_key_session(config: NVRConfig) -> requests.Session:
    s = requests.Session()
    s.headers["X-API-KEY"] = config.api_key
    s.verify = config.verify_ssl
    return s


def _get_auth_credentials(config: NVRConfig) -> tuple[str, str]:
    """Log in once and cache the TOKEN + CSRF token. Thread-safe."""
    if config.host in _auth_cache:
        return _auth_cache[config.host]

    with _login_lock:
        if config.host in _auth_cache:
            return _auth_cache[config.host]

        if not config.username or not config.password:
            raise RuntimeError(
                "Video download requires nvr.username and nvr.password in config.yaml."
            )

        login_url = f"https://{config.host}/api/auth/login"
        log.info("Authenticating to NVR at %s", login_url)
        resp = requests.post(
            login_url,
            json={"username": config.username, "password": config.password},
            verify=config.verify_ssl,
            timeout=config.timeout_seconds,
        )
        resp.raise_for_status()

        token = resp.cookies.get("TOKEN")
        if not token:
            raise RuntimeError("Login succeeded but no TOKEN cookie found. Check credentials.")

        csrf = resp.headers.get("X-Csrf-Token") or resp.headers.get("x-updated-csrf-token") or ""
        _auth_cache[config.host] = (token, csrf)
        log.info("NVR login successful (CSRF token: %s)", bool(csrf))
        return token, csrf


def _new_session(config: NVRConfig) -> requests.Session:
    """Create a fresh per-request session using cached auth credentials."""
    token, csrf = _get_auth_credentials(config)
    s = requests.Session()
    s.verify = config.verify_ssl
    s.cookies.set("TOKEN", token, domain=config.host)
    if csrf:
        s.headers["X-Csrf-Token"] = csrf
    return s


def warm_session(config: NVRConfig) -> None:
    """Pre-authenticate before parallel downloads to avoid concurrent login attempts."""
    _get_auth_credentials(config)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def get_camera_list(config: NVRConfig) -> list[dict]:
    """Return list of camera objects from the NVR (integration API v1)."""
    url = f"{_integration_base(config)}/cameras"
    log.info("Fetching camera list from %s", url)
    with _api_key_session(config) as s:
        resp = s.get(url, timeout=config.timeout_seconds)
        resp.raise_for_status()
        cameras = resp.json()
    log.info("Found %d cameras", len(cameras))
    return cameras


_CHUNK_HOURS = 1  # NVR struggles with large exports; download in 1h windows
_FIRST_BYTE_TIMEOUT = 60  # seconds to wait for NVR to start streaming each chunk


def _ffprobe_bin(ffmpeg_bin: str) -> str:
    return str(Path(ffmpeg_bin).with_name("ffprobe.exe"))


def _get_chunk_preroll_sec(
    ffprobe_bin: str, chunk_path: Path, window_start_ms: int, window_end_ms: int
) -> float:
    """
    Return how many seconds of pre-roll are at the start of the chunk.

    The NVR seeks to the nearest keyframe before our requested start time,
    so each chunk begins a few seconds early. We detect this by comparing
    the chunk's actual duration against the expected window duration:

      pre-roll = actual_duration - expected_window_duration

    This works regardless of whether the container uses epoch-based or
    0-based PTS (this NVR uses 0-based PTS), and regardless of the
    creation_time tag (which the NVR sets to the export time, not the
    recording start time).

    Returns 0.0 if the actual duration cannot be read or the excess is
    outside the plausible range [0, 30] seconds.
    """
    expected_sec = (window_end_ms - window_start_ms) / 1000.0
    r = subprocess.run(
        [ffprobe_bin, "-v", "quiet",
         "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1",
         str(chunk_path)],
        capture_output=True, text=True,
    )
    try:
        actual_sec = float(r.stdout.strip())
        preroll = actual_sec - expected_sec
        if 0.0 <= preroll <= 30.0:
            log.debug("Chunk %s: duration=%.3fs expected=%.3fs preroll=%.3fs",
                      chunk_path.name, actual_sec, expected_sec, preroll)
            return preroll
    except ValueError:
        pass

    log.debug("Chunk %s: could not determine preroll, assuming 0", chunk_path.name)
    return 0.0


def _trim_chunk_preroll(
    ffmpeg_bin: str,
    ffprobe_bin_path: str,
    chunk_path: Path,
    preroll_sec: float,
    out_path: Path,
) -> None:
    """
    Trim preroll_sec from the start of chunk_path, writing the result to out_path.

    Uses a two-stage approach for frame accuracy with minimal re-encoding:
    1. Re-encode from the exact cut point to the first following keyframe (1-5s).
    2. Stream-copy from that keyframe to the end of the file.
    3. Concatenate both parts.

    Only the short pre-roll segment is re-encoded; the rest is stream-copied.
    """
    if preroll_sec < 0.04:  # < ~1 frame — not worth trimming
        shutil.copy2(chunk_path, out_path)
        return

    # Get the container's start_time so we can express the cut in PTS coordinates
    # for ffprobe's -read_intervals (which uses absolute PTS, not file-relative time).
    r = subprocess.run(
        [ffprobe_bin_path, "-v", "quiet",
         "-show_entries", "format=start_time",
         "-of", "default=noprint_wrappers=1:nokey=1",
         str(chunk_path)],
        capture_output=True, text=True,
    )
    try:
        file_start_pts = float(r.stdout.strip())
    except ValueError:
        file_start_pts = 0.0

    # Search for the first keyframe at or after our desired cut point.
    # Use absolute PTS coordinates so this works for both epoch-based and 0-based PTS.
    target_pts = file_start_pts + preroll_sec
    search_end_pts = target_pts + 30.0

    r = subprocess.run(
        [ffprobe_bin_path, "-v", "quiet", "-select_streams", "v:0",
         "-show_entries", "frame=pts_time",
         "-skip_frame", "nokey",
         "-read_intervals", f"{target_pts:.3f}%{search_end_pts:.3f}",
         "-of", "default=noprint_wrappers=1:nokey=1",
         str(chunk_path)],
        capture_output=True, text=True,
    )

    first_keyframe_pts: float | None = None
    for line in r.stdout.strip().splitlines():
        try:
            pts = float(line.strip())
            if pts >= target_pts:
                first_keyframe_pts = pts
                break
        except ValueError:
            continue

    tmp_dir = out_path.parent / f".trim_{chunk_path.stem}"
    tmp_dir.mkdir(exist_ok=True)

    try:
        if first_keyframe_pts is None:
            # No keyframe found in search window — re-encode the full chunk.
            log.warning("No keyframe found near %.3fs in %s; re-encoding full chunk",
                        preroll_sec, chunk_path.name)
            r = subprocess.run(
                [ffmpeg_bin, "-y", "-i", str(chunk_path),
                 "-ss", f"{preroll_sec:.6f}",
                 "-c:v", "libx264", "-preset", "ultrafast", "-crf", "18",
                 "-video_track_timescale", "90000",
                 "-c:a", "aac", str(out_path)],
                capture_output=True,
            )
            if r.returncode != 0:
                raise RuntimeError(r.stderr.decode(errors="replace")[-300:])
            return

        # keyframe_offset: seconds from file start (for ffmpeg -ss, which is always file-relative)
        keyframe_offset = first_keyframe_pts - file_start_pts
        duration_part1 = keyframe_offset - preroll_sec

        part1 = tmp_dir / "part1.mp4"
        part2 = tmp_dir / "part2.mp4"
        concat_txt = tmp_dir / "concat.txt"

        # Part 1: accurate re-encode of the short pre-roll gap (preroll_sec → keyframe_offset).
        # -ss after -i = accurate/decoded seek (not keyframe-boundary).
        # -video_track_timescale 90000 forces the MP4 container to use the same timescale
        # as the NVR's original H.264 stream (1/90000). Without this, libx264 defaults to
        # 1/15360, while Part 2 (stream-copied) retains 1/90000. The concat demuxer then
        # misinterprets Part 2's raw PTS ticks as 1/15360, inflating video duration by
        # 90000/15360 ≈ 5.86× (3600s → ~21,093s). Matching timescales in both parts
        # ensures the final concat reports the correct ~3600s duration.
        r1 = subprocess.run(
            [ffmpeg_bin, "-y", "-i", str(chunk_path),
             "-ss", f"{preroll_sec:.6f}", "-t", f"{duration_part1:.6f}",
             "-c:v", "libx264", "-preset", "ultrafast", "-crf", "18",
             "-video_track_timescale", "90000",
             "-c:a", "aac", str(part1)],
            capture_output=True,
        )
        if r1.returncode != 0:
            raise RuntimeError(
                f"Part1 encode failed: {r1.stderr.decode(errors='replace')[-300:]}")

        # Part 2: fast seek to the keyframe, then stream-copy to end.
        # -ss before -i is fast seek; seeking to an exact keyframe is accurate.
        r2 = subprocess.run(
            [ffmpeg_bin, "-y",
             "-ss", f"{keyframe_offset:.6f}", "-i", str(chunk_path),
             "-c", "copy", str(part2)],
            capture_output=True,
        )
        if r2.returncode != 0:
            raise RuntimeError(
                f"Part2 copy failed: {r2.stderr.decode(errors='replace')[-300:]}")

        # Concatenate part1 + part2 into the final trimmed chunk.
        with open(concat_txt, "w") as f:
            f.write(f"file '{str(part1).replace(chr(92), '/')}'\n")
            f.write(f"file '{str(part2).replace(chr(92), '/')}'\n")

        r3 = subprocess.run(
            [ffmpeg_bin, "-y", "-f", "concat", "-safe", "0",
             "-i", str(concat_txt), "-c", "copy", str(out_path)],
            capture_output=True,
        )
        if r3.returncode != 0:
            raise RuntimeError(
                f"Concat failed: {r3.stderr.decode(errors='replace')[-300:]}")

        log.debug("Trimmed %s: removed %.3fs preroll (re-encoded %.3fs, copied rest)",
                  chunk_path.name, preroll_sec, duration_part1)

    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _download_single_window(
    config: NVRConfig,
    camera_id: str,
    start_ms: int,
    end_ms: int,
    output_path: Path,
    label: str,
) -> int:
    """Download one time window to output_path. Returns bytes written."""
    url = f"{_legacy_base(config)}/video/export"
    params = {"camera": camera_id, "start": start_ms, "end": end_ms}

    last_exc: Exception | None = None
    for attempt in range(1, _MAX_RETRIES + 1):
        try:
            s = _new_session(config)
            with s.get(url, params=params,
                       timeout=(_FIRST_BYTE_TIMEOUT, None), stream=True) as resp:
                if resp.status_code == 401 and attempt == 1:
                    log.warning("Session expired, re-authenticating...")
                    _auth_cache.pop(config.host, None)
                resp.raise_for_status()
                bytes_written = 0
                with open(output_path, "wb") as f:
                    for chunk in resp.iter_content(chunk_size=_CHUNK_SIZE):
                        if chunk:
                            f.write(chunk)
                            bytes_written += len(chunk)
            return bytes_written
        except (requests.RequestException, OSError) as exc:
            last_exc = exc
            if attempt < _MAX_RETRIES:
                delay = _RETRY_BASE_DELAY * (2 ** (attempt - 1))
                log.warning("  %s attempt %d/%d failed (%s). Retrying in %ds...",
                            label, attempt, _MAX_RETRIES, exc, delay)
                if output_path.exists():
                    output_path.unlink()
                time.sleep(delay)
    raise RuntimeError(f"All {_MAX_RETRIES} attempts failed for {label}") from last_exc


def download_video(
    config: NVRConfig,
    camera_id: str,
    start_epoch_ms: int,
    end_epoch_ms: int,
    output_path: Path,
    skip_if_exists: bool = True,
    ffmpeg_bin: str = "ffmpeg",
    keep_chunks: bool = False,
) -> Path:
    """
    Download footage for a time range by fetching 1-hour windows and
    concatenating them with ffmpeg. The NVR cannot prepare large exports
    quickly enough to stream directly.

    Each chunk is trimmed after download to remove NVR pre-roll: the NVR
    seeks to the nearest keyframe before our requested start, so each chunk
    may begin 1-5s early. We detect this offset and re-encode only the short
    pre-roll segment for frame-accurate alignment before concatenating.
    """
    if skip_if_exists and output_path.exists() and output_path.stat().st_size > 0:
        log.info("Skipping download (already exists): %s", output_path.name)
        return output_path

    output_path.parent.mkdir(parents=True, exist_ok=True)
    ffprobe = _ffprobe_bin(ffmpeg_bin)

    window_ms = _CHUNK_HOURS * 3_600_000
    windows: list[tuple[int, int]] = []
    t = start_epoch_ms
    while t < end_epoch_ms:
        windows.append((t, min(t + window_ms, end_epoch_ms)))
        t += window_ms

    duration_h = (end_epoch_ms - start_epoch_ms) / 3_600_000
    log.info("Downloading %.1fh of footage for camera %s in %d x %dh windows -> %s",
             duration_h, camera_id, len(windows), _CHUNK_HOURS, output_path.name)

    chunk_paths: list[Path] = []
    total_bytes = 0
    chunk_dir = output_path.parent / f".chunks_{output_path.stem}"
    chunk_dir.mkdir(exist_ok=True)

    for i, (ws, we) in enumerate(windows):
        chunk_path = chunk_dir / f"chunk_{i:04d}.mp4"
        label = f"{output_path.name} window {i+1}/{len(windows)}"
        log.info("  Fetching %s (hour %d/%d)...", label, i + 1, len(windows))
        try:
            nbytes = _download_single_window(config, camera_id, ws, we, chunk_path, label)
            if nbytes == 0:
                log.warning("  Window %d/%d returned 0 bytes (no footage?), skipping",
                            i + 1, len(windows))
                continue

            total_bytes += nbytes
            log.info("  Got %.1f MB for window %d/%d", nbytes / 1_048_576, i + 1, len(windows))

            # Trim NVR pre-roll for accurate timestamp alignment.
            # The NVR starts exports at the nearest keyframe before our requested
            # start time, so each chunk may begin 1-5s early. Detect and trim it.
            preroll = _get_chunk_preroll_sec(ffprobe, chunk_path, ws, we)
            if preroll > 0.04:
                trimmed_path = chunk_dir / f"chunk_{i:04d}_trimmed.mp4"
                log.info("  Trimming %.3fs pre-roll from chunk %d/%d",
                         preroll, i + 1, len(windows))
                try:
                    _trim_chunk_preroll(ffmpeg_bin, ffprobe, chunk_path, preroll, trimmed_path)
                    chunk_path.unlink()
                    chunk_paths.append(trimmed_path)
                except RuntimeError as exc:
                    log.warning("  Pre-roll trim failed for chunk %d/%d (%s); "
                                "using untrimmed chunk", i + 1, len(windows), exc)
                    chunk_paths.append(chunk_path)
            else:
                chunk_paths.append(chunk_path)

        except RuntimeError as exc:
            log.error("  Skipping window %d/%d: %s", i + 1, len(windows), exc)

    if not chunk_paths:
        raise RuntimeError(f"No footage downloaded for camera {camera_id}")

    # Concatenate chunks with ffmpeg
    if len(chunk_paths) == 1:
        chunk_paths[0].rename(output_path)
    else:
        concat_list = chunk_dir / "concat.txt"
        with open(concat_list, "w") as f:
            for p in chunk_paths:
                escaped = str(p).replace("\\", "/").replace("'", "\\'")
                f.write(f"file '{escaped}'\n")
        log.info("  Concatenating %d chunks → %s (may take several minutes)...",
                 len(chunk_paths), output_path.name)
        result = subprocess.run(
            [ffmpeg_bin, "-y", "-f", "concat", "-safe", "0",
             "-i", str(concat_list),
             "-c:v", "copy",
             "-c:a", "aac", "-af", "aresample=async=1",
             str(output_path)],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"ffmpeg chunk concat failed: "
                f"{result.stderr.decode(errors='replace')[-500:]}"
            )
        if not output_path.exists() or output_path.stat().st_size == 0:
            raise RuntimeError(f"ffmpeg concat produced empty output: {output_path.name}")

    if keep_chunks:
        visible_dir = output_path.parent / f"chunks_{output_path.stem}"
        if visible_dir.exists():
            shutil.rmtree(visible_dir, ignore_errors=True)
        chunk_dir.rename(visible_dir)
        log.info("Chunks kept at %s", visible_dir)
    else:
        shutil.rmtree(chunk_dir, ignore_errors=True)

    mb = total_bytes / 1_048_576
    log.info("Downloaded %.1f MB total -> %s", mb, output_path.name)
    return output_path
