"""Visualization and artifact saving utilities for Stage 2 perception outputs."""

from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np

from configs import PathConfig
from perception.scene_understanding import SceneObservation

logger = logging.getLogger("robomind.perception.visualization")

_COLOR_BGR_MAP: dict[str, tuple[int, int, int]] = {
    "RED": (40, 40, 235),
    "BLUE": (235, 110, 40),
    "GREEN": (55, 195, 65),
    "YELLOW": (35, 210, 240),
    "PURPLE": (200, 70, 175),
}


def render_depth_colormap(
    depth_m: np.ndarray,
    min_depth_m: float = 0.8,
    max_depth_m: float = 3.5,
) -> np.ndarray:
    """Convert metric depth (metres) to an RGB uint8 Turbo colormap for inspection."""
    arr = np.asarray(depth_m, dtype=np.float32)
    clipped = np.clip(arr, min_depth_m, max_depth_m)
    norm = ((clipped - min_depth_m) / max(1e-6, max_depth_m - min_depth_m) * 255.0).astype(np.uint8)
    bgr = cv2.applyColorMap(norm, cv2.COLORMAP_TURBO)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def annotate_scene(rgb: np.ndarray, observation: SceneObservation) -> np.ndarray:
    """Draw bounding boxes, pixel centroids, and a non-overlapping HUD table onto RGB."""
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    banner = (
        f"RoboMind Perception (Camera RGB-D Estimate) | "
        f"{len(observation.objects)} objects | {observation.processing_time_ms:.1f} ms"
    )
    cv2.rectangle(bgr, (0, 0), (bgr.shape[1], 26), (24, 24, 28), thickness=cv2.FILLED)
    cv2.putText(
        bgr,
        banner,
        (10, 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (235, 240, 245),
        1,
        cv2.LINE_AA,
    )

    # Draw compact object bounding boxes, centroids, and short IDs in the scene.
    for obj in observation.objects:
        x, y, w, h = obj.bbox
        cx, cy = int(round(obj.centroid_pixel[0])), int(round(obj.centroid_pixel[1]))
        box_bgr = _COLOR_BGR_MAP.get(obj.color.upper(), (220, 220, 220))

        cv2.rectangle(bgr, (x, y), (x + w, y + h), box_bgr, 2)
        cv2.circle(bgr, (cx, cy), 4, (255, 255, 255), thickness=-1)
        cv2.circle(bgr, (cx, cy), 2, box_bgr, thickness=-1)

        short_tag = obj.object_id
        tag_y = y - 5 if y > 40 else y + h + 13
        cv2.putText(
            bgr,
            short_tag,
            (x, tag_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            (15, 15, 18),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            bgr,
            short_tag,
            (x, tag_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            box_bgr,
            1,
            cv2.LINE_AA,
        )

    # Render a compact non-overlapping summary panel in the top-left corner.
    if observation.objects:
        row_h = 18
        panel_w = 345
        panel_h = 22 + len(observation.objects) * row_h
        overlay = bgr.copy()
        cv2.rectangle(overlay, (8, 32), (8 + panel_w, 32 + panel_h), (20, 22, 26), cv2.FILLED)
        cv2.addWeighted(overlay, 0.78, bgr, 0.22, 0.0, bgr)
        cv2.putText(
            bgr,
            "ID          Color   Px(u,v)    Est World(x,y,z)m   Score",
            (14, 47),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.36,
            (185, 195, 210),
            1,
            cv2.LINE_AA,
        )
        for i, obj in enumerate(observation.objects):
            row_y = 64 + i * row_h
            box_bgr = _COLOR_BGR_MAP.get(obj.color.upper(), (220, 220, 220))
            cx, cy = int(round(obj.centroid_pixel[0])), int(round(obj.centroid_pixel[1]))
            wx, wy, wz = obj.position_world
            cv2.rectangle(bgr, (14, row_y - 9), (22, row_y - 1), box_bgr, cv2.FILLED)
            line = (
                f"{obj.object_id:<11s} {obj.color:<6s} ({cx:3d},{cy:3d}) "
                f"({wx:5.2f},{wy:5.2f},{wz:4.2f}) {obj.detection_score:.2f}"
            )
            cv2.putText(
                bgr,
                line,
                (27, row_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                (240, 242, 245),
                1,
                cv2.LINE_AA,
            )

    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def save_stage2_artifacts(
    rgb: np.ndarray,
    depth_m: np.ndarray,
    annotated_rgb: np.ndarray,
    observation: SceneObservation,
    output_dir: Path | str | None = None,
) -> dict[str, Path]:
    """Save RGB, depth visualization, annotated image, and JSON observation to ``artifacts/stage2``."""
    target_dir = (
        Path(output_dir).resolve()
        if output_dir is not None
        else (PathConfig().root_dir / "artifacts" / "stage2").resolve()
    )
    target_dir.mkdir(parents=True, exist_ok=True)

    rgb_path = target_dir / "rgb_overview.png"
    depth_path = target_dir / "depth_visualization.png"
    annotated_path = target_dir / "annotated_overview.png"
    json_path = target_dir / "scene_observation.json"

    depth_vis_rgb = render_depth_colormap(depth_m)

    cv2.imwrite(str(rgb_path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(depth_path), cv2.cvtColor(depth_vis_rgb, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(annotated_path), cv2.cvtColor(annotated_rgb, cv2.COLOR_RGB2BGR))
    json_path.write_text(observation.to_json(indent=2), encoding="utf-8")

    logger.info("Saved Stage 2 visual and JSON outputs to %s", target_dir)
    return {
        "rgb": rgb_path,
        "depth_visualization": depth_path,
        "annotated_rgb": annotated_path,
        "scene_json": json_path,
    }
