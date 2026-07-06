from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


class ConfigError(Exception):
    pass


def _hhmm_to_sec(s: str) -> int:
    """'HH:MM' -> seconds since midnight. '24:00' -> 86400."""
    h, m = str(s).split(":")
    return int(h) * 3600 + int(m) * 60


@dataclass
class ScanWindow:
    """Hours of the day to scan (24h clock). Default = full day (safe)."""
    start: str = "00:00"
    end: str = "24:00"

    def bounds_seconds(self) -> tuple[int, int]:
        return _hhmm_to_sec(self.start), _hhmm_to_sec(self.end)

    def is_full_day(self) -> bool:
        return self.bounds_seconds() == (0, 86400)


def _parse_scan_window(raw: dict | None, default: ScanWindow | None = None) -> ScanWindow | None:
    if raw is None:
        return default
    return ScanWindow(start=str(raw.get("start", "00:00")), end=str(raw.get("end", "24:00")))


@dataclass
class NVRConfig:
    host: str
    api_key: str
    username: str = ""
    password: str = ""
    verify_ssl: bool = False
    timeout_seconds: int = 60
    download_retries: int = 3
    retry_backoff_seconds: int = 10


@dataclass
class ClaudeConfig:
    api_key: str
    model: str = "claude-sonnet-4-6"          # narration TEXT model (daily .txt)
    max_tokens: int = 2048
    judgment_model: str = "claude-haiku-4-5"  # vision JUDGE
    editorial_model: str = "claude-opus-4-8"  # story EDITOR (text)
    use_batches: bool = True                  # Batches API for judging (50% off, async)
    daily_cost_cap_usd: float = 5.0           # halt judging if a run would exceed this; 0 = no cap


@dataclass
class Paths:
    output_dir: Path
    temp_dir: Path
    log_dir: Path
    ffmpeg_bin: str
    yolo_model: Path


@dataclass
class DetectionConfig:
    frame_sample_interval: int = 30
    bird_confidence: float = 0.40             # min YOLO conf to count a bird PRESENT (was confidence_threshold)
    clip_padding_seconds: float = 2.0
    target_classes: list[int] = field(default_factory=lambda: [14, 15, 16])
    iou_merge_threshold_seconds: float = 5.0
    batch_size: int = 32
    half_precision: bool = True
    # --- occupied-nest additions ---
    mode: str = "auto"                        # auto | arrivals | activity (global default)
    compute_audio: bool = False
    scan_window: ScanWindow = field(default_factory=ScanWindow)
    activity_min_gap_seconds: float = 20.0
    activity_use_motion: bool = False         # pixel-diff motion as a clip trigger. OFF: unreliable on
                                              #   IR/night (sensor grain reads as motion). Clips come from
                                              #   YOLO detections instead. See docs/architecture.md.
    activity_motion_sensitivity: float = 3.0  # only used when activity_use_motion=true
    activity_audio_sensitivity: float = 3.0
    activity_min_stable_frames: int = 2


@dataclass
class CameraConfig:
    id: str
    label: str
    bird_confidence: float | None = None      # overrides detection.bird_confidence (was confidence_threshold)
    stream_position: str = "top"              # top | bottom in the stitched vstack view
    enabled: bool = True


@dataclass
class SiteConfig:
    name: str
    output_slug: str
    cameras: list[CameraConfig]
    stream_stitched: bool = False
    enabled: bool = True                       # False = skip this site this run
    download: bool = True                      # False = use existing footage (per-site dry-run)
    detection_mode: str | None = None          # None = inherit detection.mode
    species: list[str] = field(default_factory=list)
    judgment_enabled: bool = True
    scan_window: ScanWindow | None = None      # None = inherit detection.scan_window

    def effective_mode(self, detection: "DetectionConfig") -> str:
        return self.detection_mode or detection.mode

    def effective_scan_window(self, detection: "DetectionConfig") -> ScanWindow:
        return self.scan_window or detection.scan_window


@dataclass
class PipelineConfig:
    skip_download_if_exists: bool = True
    cleanup_temp_on_success: bool = True
    max_parallel_downloads: int = 2
    max_parallel_detections: int = 12
    keep_chunks: bool = False
    keep_clips: bool = True                     # move keeper clips to the durable library
    clips_library_subdir: str = "clips"


@dataclass
class CatalogConfig:
    db_path: Path


@dataclass
class JudgmentConfig:
    enabled: bool = False
    frames_per_clip: int = 6
    frame_downscale_px: int = 512
    max_clips_per_run: int = 500               # per box per day (0 = unlimited)
    estimate_cost: bool = False


@dataclass
class AutolabelConfig:
    enabled: bool = True
    mine_negatives: bool = True
    mine_positives: bool = True


@dataclass
class AppConfig:
    nvr: NVRConfig
    claude: ClaudeConfig
    paths: Paths
    detection: DetectionConfig
    pipeline: PipelineConfig
    sites: list[SiteConfig]
    catalog: CatalogConfig
    judgment: JudgmentConfig
    autolabel: AutolabelConfig


def _require(d: dict, *keys: str, context: str = "") -> Any:
    val = d
    for k in keys:
        if not isinstance(val, dict) or k not in val:
            path = ".".join(keys)
            raise ConfigError(f"Missing required config field: {context}{path}")
        val = val[k]
    return val


def load_config(config_path: str | Path = "config/config.yaml") -> AppConfig:
    config_path = Path(config_path)
    if not config_path.exists():
        raise ConfigError(f"Config file not found: {config_path}")

    with open(config_path, encoding="utf-8") as f:
        raw: dict = yaml.safe_load(f)

    if not isinstance(raw, dict):
        raise ConfigError("Config file is empty or not valid YAML")

    # NVR
    nvr_raw = _require(raw, "nvr", context="")
    nvr = NVRConfig(
        host=_require(nvr_raw, "host", context="nvr."),
        api_key=_require(nvr_raw, "api_key", context="nvr."),
        username=nvr_raw.get("username", ""),
        password=nvr_raw.get("password", ""),
        verify_ssl=nvr_raw.get("verify_ssl", False),
        timeout_seconds=nvr_raw.get("timeout_seconds", 60),
        download_retries=nvr_raw.get("download_retries", 3),
        retry_backoff_seconds=nvr_raw.get("retry_backoff_seconds", 10),
    )

    # Claude
    claude_raw = _require(raw, "claude", context="")
    claude = ClaudeConfig(
        api_key=_require(claude_raw, "api_key", context="claude."),
        model=claude_raw.get("model", "claude-sonnet-4-6"),
        max_tokens=claude_raw.get("max_tokens", 2048),
        judgment_model=claude_raw.get("judgment_model", "claude-haiku-4-5"),
        editorial_model=claude_raw.get("editorial_model", "claude-opus-4-8"),
        use_batches=claude_raw.get("use_batches", True),
        daily_cost_cap_usd=claude_raw.get("daily_cost_cap_usd", 5.0),
    )

    # Paths
    paths_raw = _require(raw, "paths", context="")
    paths = Paths(
        output_dir=Path(_require(paths_raw, "output_dir", context="paths.")),
        temp_dir=Path(_require(paths_raw, "temp_dir", context="paths.")),
        log_dir=Path(_require(paths_raw, "log_dir", context="paths.")),
        ffmpeg_bin=_require(paths_raw, "ffmpeg_bin", context="paths."),
        yolo_model=Path(_require(paths_raw, "yolo_model", context="paths.")),
    )

    # Detection
    det_raw = raw.get("detection", {})
    # bird_confidence with legacy alias confidence_threshold (one release)
    bird_conf = det_raw.get("bird_confidence", det_raw.get("confidence_threshold", 0.40))
    act_raw = det_raw.get("activity", {}) or {}
    detection = DetectionConfig(
        frame_sample_interval=det_raw.get("frame_sample_interval", 30),
        bird_confidence=bird_conf,
        clip_padding_seconds=det_raw.get("clip_padding_seconds", 2.0),
        target_classes=det_raw.get("target_classes", [14, 15, 16]),
        iou_merge_threshold_seconds=det_raw.get("iou_merge_threshold_seconds", 5.0),
        batch_size=det_raw.get("batch_size", 32),
        half_precision=det_raw.get("half_precision", True),
        mode=det_raw.get("mode", "auto"),
        compute_audio=det_raw.get("compute_audio", False),
        scan_window=_parse_scan_window(det_raw.get("scan_window"), ScanWindow()),
        activity_min_gap_seconds=act_raw.get("min_gap_seconds", 20.0),
        activity_use_motion=act_raw.get("use_motion", False),
        activity_motion_sensitivity=act_raw.get("motion_sensitivity", 3.0),
        activity_audio_sensitivity=act_raw.get("audio_sensitivity", 3.0),
        activity_min_stable_frames=act_raw.get("min_stable_frames", 2),
    )

    # Pipeline
    pipe_raw = raw.get("pipeline", {})
    pipeline = PipelineConfig(
        skip_download_if_exists=pipe_raw.get("skip_download_if_exists", True),
        cleanup_temp_on_success=pipe_raw.get("cleanup_temp_on_success", True),
        max_parallel_downloads=pipe_raw.get("max_parallel_downloads", 2),
        max_parallel_detections=pipe_raw.get("max_parallel_detections", 4),
        keep_chunks=pipe_raw.get("keep_chunks", False),
        keep_clips=pipe_raw.get("keep_clips", True),
        clips_library_subdir=pipe_raw.get("clips_library_subdir", "clips"),
    )

    # Catalog (defaults next to the data root if unspecified)
    cat_raw = raw.get("catalog", {}) or {}
    default_db = paths.output_dir.parent / "catalog.sqlite"
    catalog = CatalogConfig(db_path=Path(cat_raw.get("db_path", default_db)))

    # Judgment
    jud_raw = raw.get("judgment", {}) or {}
    judgment = JudgmentConfig(
        enabled=jud_raw.get("enabled", False),
        frames_per_clip=jud_raw.get("frames_per_clip", 6),
        frame_downscale_px=jud_raw.get("frame_downscale_px", 512),
        max_clips_per_run=jud_raw.get("max_clips_per_run", 500),
        estimate_cost=jud_raw.get("estimate_cost", False),
    )

    # Autolabel
    al_raw = raw.get("autolabel", {}) or {}
    autolabel = AutolabelConfig(
        enabled=al_raw.get("enabled", True),
        mine_negatives=al_raw.get("mine_negatives", True),
        mine_positives=al_raw.get("mine_positives", True),
    )

    # Sites
    sites_raw = _require(raw, "sites", context="")
    if not isinstance(sites_raw, list) or len(sites_raw) == 0:
        raise ConfigError("Config must define at least one site under 'sites'")

    sites: list[SiteConfig] = []
    for i, s in enumerate(sites_raw):
        cameras = [
            CameraConfig(
                id=c["id"],
                label=c["label"],
                bird_confidence=c.get("bird_confidence", c.get("confidence_threshold")),
                stream_position=c.get("stream_position", "top"),
                enabled=c.get("enabled", True),
            )
            for c in _require(s, "cameras", context=f"sites[{i}].")
        ]
        sites.append(
            SiteConfig(
                name=_require(s, "name", context=f"sites[{i}]."),
                output_slug=_require(s, "output_slug", context=f"sites[{i}]."),
                cameras=cameras,
                stream_stitched=s.get("stream_stitched", False),
                enabled=s.get("enabled", True),
                download=s.get("download", True),
                detection_mode=s.get("detection_mode"),
                species=s.get("species", []) or [],
                judgment_enabled=s.get("judgment_enabled", True),
                scan_window=_parse_scan_window(s.get("scan_window"), None),
            )
        )

    return AppConfig(
        nvr=nvr,
        claude=claude,
        paths=paths,
        detection=detection,
        pipeline=pipeline,
        sites=sites,
        catalog=catalog,
        judgment=judgment,
        autolabel=autolabel,
    )
