from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


class ConfigError(Exception):
    pass


@dataclass
class NVRConfig:
    host: str
    api_key: str
    username: str = ""
    password: str = ""
    verify_ssl: bool = False
    timeout_seconds: int = 60


@dataclass
class ClaudeConfig:
    api_key: str
    model: str = "claude-sonnet-4-6"
    max_tokens: int = 2048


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
    confidence_threshold: float = 0.40
    clip_padding_seconds: float = 2.0
    target_classes: list[int] = field(default_factory=lambda: [14, 15, 16])
    iou_merge_threshold_seconds: float = 5.0
    batch_size: int = 32
    half_precision: bool = True


@dataclass
class CameraConfig:
    id: str
    label: str
    confidence_threshold: float | None = None  # overrides detection.confidence_threshold if set
    stream_position: str = "top"  # "top" or "bottom" in the stitched vstack view


@dataclass
class SiteConfig:
    name: str
    output_slug: str
    cameras: list[CameraConfig]
    stream_stitched: bool = False  # if True, extract clips from stitched NAS recording


@dataclass
class PipelineConfig:
    skip_download_if_exists: bool = True
    cleanup_temp_on_success: bool = True
    max_parallel_downloads: int = 2
    max_parallel_detections: int = 12
    keep_chunks: bool = False


@dataclass
class AppConfig:
    nvr: NVRConfig
    claude: ClaudeConfig
    paths: Paths
    detection: DetectionConfig
    pipeline: PipelineConfig
    sites: list[SiteConfig]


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
    )

    # Claude
    claude_raw = _require(raw, "claude", context="")
    claude = ClaudeConfig(
        api_key=_require(claude_raw, "api_key", context="claude."),
        model=claude_raw.get("model", "claude-sonnet-4-6"),
        max_tokens=claude_raw.get("max_tokens", 2048),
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
    detection = DetectionConfig(
        frame_sample_interval=det_raw.get("frame_sample_interval", 30),
        confidence_threshold=det_raw.get("confidence_threshold", 0.40),
        clip_padding_seconds=det_raw.get("clip_padding_seconds", 2.0),
        target_classes=det_raw.get("target_classes", [14, 15, 16]),
        iou_merge_threshold_seconds=det_raw.get("iou_merge_threshold_seconds", 5.0),
        batch_size=det_raw.get("batch_size", 32),
        half_precision=det_raw.get("half_precision", True),
    )

    # Pipeline
    pipe_raw = raw.get("pipeline", {})
    pipeline = PipelineConfig(
        skip_download_if_exists=pipe_raw.get("skip_download_if_exists", True),
        cleanup_temp_on_success=pipe_raw.get("cleanup_temp_on_success", True),
        max_parallel_downloads=pipe_raw.get("max_parallel_downloads", 2),
        max_parallel_detections=pipe_raw.get("max_parallel_detections", 4),
        keep_chunks=pipe_raw.get("keep_chunks", False),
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
                confidence_threshold=c.get("confidence_threshold"),
                stream_position=c.get("stream_position", "top"),
            )
            for c in _require(s, "cameras", context=f"sites[{i}].")
        ]
        sites.append(
            SiteConfig(
                name=_require(s, "name", context=f"sites[{i}]."),
                output_slug=_require(s, "output_slug", context=f"sites[{i}]."),
                cameras=cameras,
                stream_stitched=s.get("stream_stitched", False),
            )
        )

    return AppConfig(
        nvr=nvr,
        claude=claude,
        paths=paths,
        detection=detection,
        pipeline=pipeline,
        sites=sites,
    )
