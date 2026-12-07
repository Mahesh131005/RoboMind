"""Structured scene understanding combining 2D detections and 3D depth localization."""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from configs import PathConfig
from perception.camera import CameraParameters
from perception.color_detector import ColorDetection, ColorDetectorConfig, ColorObjectDetector
from perception.localization import (
    LocalizationConfig,
    LocalizationError,
    estimate_container_world_position,
    estimate_cube_world_position,
)

logger = logging.getLogger("robomind.perception.scene_understanding")


@dataclass(frozen=True)
class ObjectDetection:
    """Structured representation of a single perceived object in the scene."""

    object_id: str
    category: str
    color: str
    bbox: tuple[int, int, int, int]
    centroid_pixel: tuple[float, float]
    position_world: tuple[float, float, float]
    mask_area: int
    detection_score: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize detection to a plain JSON-compatible dictionary."""
        return {
            "object_id": self.object_id,
            "category": self.category,
            "color": self.color,
            "bbox": list(self.bbox),
            "centroid_pixel": [round(self.centroid_pixel[0], 2), round(self.centroid_pixel[1], 2)],
            "position_world": [round(float(v), 5) for v in self.position_world],
            "mask_area": self.mask_area,
            "detection_score": self.detection_score,
        }


@dataclass(frozen=True)
class SceneObservation:
    """Structured perception output for a single synchronized camera frame."""

    timestamp: float
    image_width: int
    image_height: int
    objects: list[ObjectDetection]
    processing_time_ms: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize scene observation to a JSON-compatible dictionary."""
        return {
            "timestamp": round(self.timestamp, 4),
            "image_width": self.image_width,
            "image_height": self.image_height,
            "processing_time_ms": round(self.processing_time_ms, 3),
            "object_count": len(self.objects),
            "objects": [obj.to_dict() for obj in self.objects],
        }

    def to_json(self, indent: int = 2) -> str:
        """Serialize scene observation to a formatted JSON string."""
        return json.dumps(self.to_dict(), indent=indent)


def load_perception_settings(
    config_path: Path | str | None = None,
) -> tuple[ColorDetectorConfig, LocalizationConfig, dict[str, Any]]:
    """Load detector, localization, and camera settings from ``perception_config.json``."""
    target = (
        Path(config_path)
        if config_path is not None
        else PathConfig().configs_dir / "perception_config.json"
    )
    if not target.is_file():
        raise FileNotFoundError(f"Perception config file not found: {target}")

    payload: dict[str, Any] = json.loads(target.read_text(encoding="utf-8"))
    detector_cfg = ColorDetectorConfig.from_json(target)

    scene_sec = payload.get("scene", {})
    loc_sec = payload.get("localization", {})
    loc_cfg = LocalizationConfig(
        table_top_z=float(scene_sec.get("table_top_z", 0.0)),
        cube_size_m=float(scene_sec.get("cube_size_m", 0.05)),
        container_height_m=float(scene_sec.get("container_height_m", 0.075)),
        min_valid_depth_m=float(loc_sec.get("min_valid_depth_m", 0.05)),
        max_valid_depth_m=float(loc_sec.get("max_valid_depth_m", 15.0)),
        top_surface_percentile=float(loc_sec.get("top_surface_percentile", 75.0)),
        min_valid_pixels=int(loc_sec.get("min_valid_pixels", 8)),
    )
    return detector_cfg, loc_cfg, payload


def _build_object_id(det: ColorDetection, seen_counts: dict[str, int]) -> str:
    base = "container" if det.category == "container" else f"cube_{det.color.lower()}"
    count = seen_counts.get(base, 0) + 1
    seen_counts[base] = count
    return base if count == 1 else f"{base}_{count}"


class SceneUnderstanding:
    """Camera-only perception pipeline producing structured 3D scene observations."""

    def __init__(
        self,
        detector: ColorObjectDetector | None = None,
        localization_config: LocalizationConfig | None = None,
        config_path: Path | str | None = None,
    ) -> None:
        if detector is not None and localization_config is not None:
            self.detector = detector
            self.localization_config = localization_config
        else:
            det_cfg, loc_cfg, _ = load_perception_settings(config_path=config_path)
            self.detector = detector or ColorObjectDetector(det_cfg)
            self.localization_config = localization_config or loc_cfg

        self._last_observation: SceneObservation | None = None

    def detect_scene(
        self,
        rgb: np.ndarray,
        depth: np.ndarray,
        camera_parameters: CameraParameters,
        timestamp: float = 0.0,
    ) -> SceneObservation:
        """Detect objects from RGB and estimate 3D world coordinates from depth."""
        t_start = time.perf_counter()

        if depth.shape != rgb.shape[:2]:
            raise ValueError(
                f"RGB shape {rgb.shape[:2]} and depth shape {depth.shape} must match"
            )

        raw_detections = self.detector.detect(rgb)
        seen_counts: dict[str, int] = {}
        objects: list[ObjectDetection] = []

        for det in raw_detections:
            try:
                if det.category == "container":
                    pos_world = estimate_container_world_position(
                        det.mask, depth, camera_parameters, self.localization_config
                    )
                else:
                    pos_world = estimate_cube_world_position(
                        det.mask, depth, camera_parameters, self.localization_config
                    )
            except LocalizationError as exc:
                logger.warning("Skipping %s localization: %s", det.class_name, exc)
                continue

            obj_id = _build_object_id(det, seen_counts)
            objects.append(
                ObjectDetection(
                    object_id=obj_id,
                    category=det.category,
                    color=det.color,
                    bbox=det.bbox,
                    centroid_pixel=det.centroid_pixel,
                    position_world=(float(pos_world[0]), float(pos_world[1]), float(pos_world[2])),
                    mask_area=det.mask_area,
                    detection_score=det.detection_score,
                )
            )

        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        obs = SceneObservation(
            timestamp=float(timestamp),
            image_width=int(rgb.shape[1]),
            image_height=int(rgb.shape[0]),
            objects=objects,
            processing_time_ms=elapsed_ms,
        )
        self._last_observation = obs
        return obs

    def find_object(
        self,
        color: str,
        observation: SceneObservation | None = None,
    ) -> ObjectDetection | None:
        """Find the first detected object matching ``color`` (or ``CONTAINER``)."""
        obs = observation or self._last_observation
        if obs is None:
            return None
        query = color.strip().upper()
        for obj in obs.objects:
            if obj.color.upper() == query or (
                query == "CONTAINER" and obj.category.upper() == "CONTAINER"
            ):
                return obj
        return None

    def find_objects_by_category(
        self,
        category: str,
        observation: SceneObservation | None = None,
    ) -> list[ObjectDetection]:
        """Return all detected objects matching ``category`` (e.g. ``'cube'`` or ``'container'``)."""
        obs = observation or self._last_observation
        if obs is None:
            return []
        query = category.strip().lower()
        return [obj for obj in obs.objects if obj.category.lower() == query]

    def get_scene_summary(self, observation: SceneObservation | None = None) -> str:
        """Format a human-readable summary of perceived objects and 3D estimates."""
        obs = observation or self._last_observation
        if obs is None:
            return "No scene observation captured yet."

        lines = [
            f"Scene Observation (t={obs.timestamp:.3f}s, "
            f"{obs.image_width}x{obs.image_height}, "
            f"objects={len(obs.objects)}, time={obs.processing_time_ms:.2f} ms):"
        ]
        if not obs.objects:
            lines.append("  (No objects detected)")
            return "\n".join(lines)

        for obj in obs.objects:
            px, py = obj.centroid_pixel
            wx, wy, wz = obj.position_world
            lines.append(
                f"  - {obj.object_id:<12s} | cat={obj.category:<9s} | color={obj.color:<6s} | "
                f"px=({px:5.1f}, {py:5.1f}) | world_est=({wx:6.3f}, {wy:6.3f}, {wz:6.3f}) m | "
                f"area={obj.mask_area:4d} | score={obj.detection_score:.3f}"
            )
        return "\n".join(lines)
