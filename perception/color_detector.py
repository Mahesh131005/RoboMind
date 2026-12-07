"""OpenCV HSV color-based object detection for RoboMind AI."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from configs import PathConfig

logger = logging.getLogger("robomind.perception.color_detector")

REQUIRED_DETECTION_CLASSES: tuple[str, ...] = (
    "RED",
    "BLUE",
    "GREEN",
    "YELLOW",
    "CONTAINER",
)


class DetectionError(ValueError):
    """Raised when image input or detector configuration is invalid."""


@dataclass(frozen=True)
class ColorDetectorConfig:
    """Configurable HSV segmentation and morphological filtering parameters."""

    hsv_ranges: dict[str, list[tuple[tuple[int, int, int], tuple[int, int, int]]]] = field(
        default_factory=lambda: {
            "RED": [((0, 110, 70), (10, 255, 255)), ((170, 110, 70), (180, 255, 255))],
            "BLUE": [((100, 110, 60), (130, 255, 255))],
            "GREEN": [((40, 80, 60), (85, 255, 255))],
            "YELLOW": [((18, 110, 100), (36, 255, 255))],
            "CONTAINER": [((132, 70, 50), (165, 255, 255))],
        }
    )
    min_contour_area: int = 60
    max_contour_area: int = 50000
    morph_kernel_size: int = 5
    morph_open_iterations: int = 1
    morph_close_iterations: int = 2
    min_aspect_ratio: float = 0.25
    max_aspect_ratio: float = 4.0

    def __post_init__(self) -> None:
        if self.min_contour_area < 1:
            raise DetectionError("min_contour_area must be >= 1")
        if self.max_contour_area < self.min_contour_area:
            raise DetectionError("max_contour_area must be >= min_contour_area")
        if self.morph_kernel_size < 1 or self.morph_kernel_size % 2 == 0:
            raise DetectionError("morph_kernel_size must be a positive odd integer")

    @classmethod
    def from_json(cls, config_path: Path | str | None = None) -> ColorDetectorConfig:
        """Load detector settings from ``configs/perception_config.json``."""
        target = (
            Path(config_path)
            if config_path is not None
            else PathConfig().configs_dir / "perception_config.json"
        )
        if not target.is_file():
            raise FileNotFoundError(f"Perception config file not found: {target}")

        payload: dict[str, Any] = json.loads(target.read_text(encoding="utf-8"))
        det = payload.get("detection", {})
        raw_ranges = det.get("hsv_ranges", {})
        parsed_ranges: dict[str, list[tuple[tuple[int, int, int], tuple[int, int, int]]]] = {}
        for cls_name, bounds_list in raw_ranges.items():
            parsed_ranges[cls_name] = [
                (
                    (int(low[0]), int(low[1]), int(low[2])),
                    (int(high[0]), int(high[1]), int(high[2])),
                )
                for low, high in bounds_list
            ]

        return cls(
            hsv_ranges=parsed_ranges or cls().hsv_ranges,
            min_contour_area=int(det.get("min_contour_area", 60)),
            max_contour_area=int(det.get("max_contour_area", 50000)),
            morph_kernel_size=int(det.get("morph_kernel_size", 5)),
            morph_open_iterations=int(det.get("morph_open_iterations", 1)),
            morph_close_iterations=int(det.get("morph_close_iterations", 2)),
            min_aspect_ratio=float(det.get("min_aspect_ratio", 0.25)),
            max_aspect_ratio=float(det.get("max_aspect_ratio", 4.0)),
        )


@dataclass(frozen=True)
class ColorDetection:
    """Single 2D object detection produced by HSV segmentation."""

    class_name: str
    category: str
    color: str
    bbox: tuple[int, int, int, int]
    centroid_pixel: tuple[float, float]
    mask: np.ndarray
    mask_area: int
    contour_area: float
    detection_score: float


def _class_to_category_and_color(class_name: str) -> tuple[str, str]:
    if class_name == "CONTAINER":
        return "container", "PURPLE"
    return "cube", class_name


def _compute_detection_score(
    contour_area: float,
    bbox_area: int,
    mean_saturation: float,
    class_name: str,
) -> float:
    """Compute a bounded [0.0, 1.0] detection quality score.

    Combines:
      - fill_ratio (50%): contour area divided by bounding-box area (compactness).
      - saturation_strength (30%): mean HSV saturation normalized to [0, 1].
      - size_plausibility (20%): soft match to expected pixel area range for cubes/container.
    """
    fill_ratio = float(np.clip(contour_area / max(1, bbox_area), 0.0, 1.0))
    sat_score = float(np.clip(mean_saturation / 255.0, 0.0, 1.0))
    ideal_area = 2800.0 if class_name == "CONTAINER" else 450.0
    size_ratio = min(contour_area / ideal_area, ideal_area / max(contour_area, 1.0))
    size_score = float(np.clip(size_ratio, 0.0, 1.0))
    score = 0.50 * fill_ratio + 0.30 * sat_score + 0.20 * size_score
    return round(float(np.clip(score, 0.0, 1.0)), 4)


class ColorObjectDetector:
    """Detects colored cubes and the purple container from RGB images using HSV thresholds."""

    def __init__(self, config: ColorDetectorConfig | None = None) -> None:
        self.config: ColorDetectorConfig = config or ColorDetectorConfig.from_json()
        k = self.config.morph_kernel_size
        self._kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))

    def _validate_rgb(self, rgb: np.ndarray) -> np.ndarray:
        if not isinstance(rgb, np.ndarray):
            raise DetectionError("RGB input must be a numpy.ndarray")
        if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.shape[0] == 0 or rgb.shape[1] == 0:
            raise DetectionError(f"Expected non-empty (H, W, 3) RGB image, got {rgb.shape}")
        if rgb.dtype != np.uint8:
            raise DetectionError(f"Expected uint8 RGB image, got {rgb.dtype}")
        return rgb

    def build_class_mask(self, hsv_image: np.ndarray, class_name: str) -> np.ndarray:
        """Threshold and morphologically clean a binary mask for ``class_name``."""
        ranges = self.config.hsv_ranges.get(class_name)
        if not ranges:
            raise DetectionError(f"No HSV ranges configured for class {class_name!r}")

        combined = np.zeros(hsv_image.shape[:2], dtype=np.uint8)
        for low, high in ranges:
            part = cv2.inRange(
                hsv_image,
                np.array(low, dtype=np.uint8),
                np.array(high, dtype=np.uint8),
            )
            combined = cv2.bitwise_or(combined, part)

        if self.config.morph_open_iterations > 0:
            combined = cv2.morphologyEx(
                combined,
                cv2.MORPH_OPEN,
                self._kernel,
                iterations=self.config.morph_open_iterations,
            )
        if self.config.morph_close_iterations > 0:
            combined = cv2.morphologyEx(
                combined,
                cv2.MORPH_CLOSE,
                self._kernel,
                iterations=self.config.morph_close_iterations,
            )
        return combined

    def detect(
        self,
        rgb: np.ndarray,
        deduplicate_per_class: bool = True,
    ) -> list[ColorDetection]:
        """Run HSV segmentation across all configured object classes."""
        rgb_valid = self._validate_rgb(rgb)
        hsv = cv2.cvtColor(rgb_valid, cv2.COLOR_RGB2HSV)
        detections: list[ColorDetection] = []

        for class_name in REQUIRED_DETECTION_CLASSES:
            if class_name not in self.config.hsv_ranges:
                continue

            class_mask = self.build_class_mask(hsv, class_name)
            contours, _ = cv2.findContours(
                class_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )

            class_candidates: list[ColorDetection] = []
            for contour in contours:
                area = float(cv2.contourArea(contour))
                if area < self.config.min_contour_area or area > self.config.max_contour_area:
                    continue

                x, y, w, h = cv2.boundingRect(contour)
                if w <= 0 or h <= 0:
                    continue
                aspect = w / float(h)
                if not (self.config.min_aspect_ratio <= aspect <= self.config.max_aspect_ratio):
                    continue

                moments = cv2.moments(contour)
                if moments["m00"] <= 0.0:
                    continue
                cx = float(moments["m10"] / moments["m00"])
                cy = float(moments["m01"] / moments["m00"])

                obj_mask = np.zeros(rgb_valid.shape[:2], dtype=np.uint8)
                cv2.drawContours(obj_mask, [contour], -1, 255, thickness=cv2.FILLED)
                mask_bool = obj_mask > 0
                mask_area = int(np.sum(mask_bool))
                if mask_area == 0:
                    continue

                mean_sat = float(np.mean(hsv[:, :, 1][mask_bool]))
                score = _compute_detection_score(area, w * h, mean_sat, class_name)
                category, color_label = _class_to_category_and_color(class_name)

                class_candidates.append(
                    ColorDetection(
                        class_name=class_name,
                        category=category,
                        color=color_label,
                        bbox=(int(x), int(y), int(w), int(h)),
                        centroid_pixel=(cx, cy),
                        mask=mask_bool,
                        mask_area=mask_area,
                        contour_area=area,
                        detection_score=score,
                    )
                )

            if deduplicate_per_class and len(class_candidates) > 1:
                # Keep the primary highest-area/score detection when a single scene object is expected.
                class_candidates.sort(key=lambda d: (d.mask_area, d.detection_score), reverse=True)
                class_candidates = [class_candidates[0]]

            detections.extend(class_candidates)

        return detections
