"""Visualization and artifact export utilities for Stage 6 world-model predictions."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from perception.camera import CameraParameters
from world_model.schemas import CUBE_ORDER, PredictedWorldState, WorldState


def _world_to_pixel(point_world: np.ndarray, camera_params: CameraParameters) -> tuple[float, float]:
    """Project a 3D world point onto pixel ``(u, v)`` using MuJoCo camera conventions."""
    p_cam = camera_params.camera_rotation_world.T @ (
        np.asarray(point_world, dtype=np.float64) - camera_params.camera_position_world
    )
    d = max(1e-4, float(-p_cam[2]))
    u = camera_params.cx + camera_params.fx * (float(p_cam[0]) / d)
    v = camera_params.cy - camera_params.fy * (float(p_cam[1]) / d)
    return float(u), float(v)

_CUBE_BGR: dict[str, tuple[int, int, int]] = {
    "cube_red": (45, 45, 235),
    "cube_blue": (235, 110, 45),
    "cube_green": (55, 195, 65),
    "cube_yellow": (35, 210, 240),
}


def render_world_model_prediction_overlay(
    rgb: np.ndarray,
    camera_params: CameraParameters,
    initial_state: WorldState,
    predicted_state: PredictedWorldState,
    actual_future_state: WorldState | None = None,
) -> np.ndarray:
    """Render current positions, predicted trajectories/uncertainty, and optional offline truth onto RGB."""
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    banner = (
        f"PREDICTED FUTURE STATE (World Model Inference - NOT Executed) | "
        f"t={predicted_state.predicted_timestamp:.2f}s (+{predicted_state.prediction_horizon_seconds:.2f}s)"
    )
    cv2.rectangle(bgr, (0, 0), (bgr.shape[1], 28), (20, 22, 32), thickness=cv2.FILLED)
    cv2.putText(bgr, banner, (10, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (235, 240, 245), 1, cv2.LINE_AA)

    init_map = initial_state.object_map()
    pred_map = predicted_state.object_map()
    actual_map = actual_future_state.object_map() if actual_future_state is not None else {}
    per_obj_unc = predicted_state.ensemble_uncertainty.get("per_object", {})

    rows_text: list[str] = []
    for cid in CUBE_ORDER:
        p0 = init_map.get(cid)
        p1 = pred_map.get(cid)
        if p0 is None or p1 is None or not p0.visible:
            continue
        color = _CUBE_BGR.get(cid, (220, 220, 220))

        u0, v0 = _world_to_pixel(np.array(p0.position_world, dtype=np.float64), camera_params)
        u1, v1 = _world_to_pixel(np.array(p1.position_world, dtype=np.float64), camera_params)
        pt0 = (int(round(u0)), int(round(v0)))
        pt1 = (int(round(u1)), int(round(v1)))

        cv2.circle(bgr, pt0, 5, color, 2)
        cv2.arrowedLine(bgr, pt0, pt1, (255, 255, 255), 2, tipLength=0.25)
        # Draw uncertainty halo scaled cleanly into pixels.
        unc_m = float(per_obj_unc.get(cid, {}).get("position_std_m", 0.002))
        halo_px = max(6, min(32, int(round(6 + unc_m * 1000.0))))
        cv2.circle(bgr, pt1, halo_px, color, 1, cv2.LINE_AA)
        cv2.circle(bgr, pt1, 4, color, -1)

        disp_cm = float(np.linalg.norm(np.array(p1.position_world) - np.array(p0.position_world)) * 100.0)
        line = f"{cid}: disp={disp_cm:.2f}cm std={unc_m*1000:.2f}mm"

        if cid in actual_map and actual_map[cid].visible:
            ua, va = _world_to_pixel(np.array(actual_map[cid].position_world, dtype=np.float64), camera_params)
            pta = (int(round(ua)), int(round(va)))
            cv2.drawMarker(bgr, pta, (0, 255, 255), markerType=cv2.MARKER_CROSS, markerSize=11, thickness=2)
            cv2.line(bgr, pt1, pta, (0, 255, 255), 1, cv2.LINE_AA)
            err_cm = float(
                np.linalg.norm(np.array(p1.position_world) - np.array(actual_map[cid].position_world)) * 100.0
            )
            line += f" err={err_cm:.2f}cm"
        rows_text.append(line)

    if rows_text:
        panel_h = 16 + 18 * len(rows_text)
        panel_w = 345
        overlay = bgr.copy()
        cv2.rectangle(overlay, (8, 34), (8 + panel_w, 34 + panel_h), (18, 20, 26), cv2.FILLED)
        cv2.addWeighted(overlay, 0.78, bgr, 0.22, 0.0, bgr)
        for idx, txt in enumerate(rows_text):
            cv2.putText(
                bgr,
                txt,
                (14, 52 + idx * 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.40,
                (235, 240, 245),
                1,
                cv2.LINE_AA,
            )

    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def save_prediction_comparison_image(
    output_path: Path | str,
    rgb: np.ndarray,
    camera_params: CameraParameters,
    initial_state: WorldState,
    predicted_state: PredictedWorldState,
    actual_future_state: WorldState | None = None,
) -> Path:
    """Save prediction overlay visualization to PNG."""
    rendered = render_world_model_prediction_overlay(
        rgb=rgb,
        camera_params=camera_params,
        initial_state=initial_state,
        predicted_state=predicted_state,
        actual_future_state=actual_future_state,
    )
    out = Path(output_path).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), cv2.cvtColor(rendered, cv2.COLOR_RGB2BGR))
    return out


def render_stage7_decision_overlay(
    rgb: np.ndarray,
    camera_params: CameraParameters,
    ranked_candidates: list[Any],
    final_observation: Any | None = None,
) -> np.ndarray:
    """Visualize Stage 7 feasible/rejected candidates, selected rank-1 pose, and final outcome."""
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    cv2.rectangle(bgr, (0, 0), (bgr.shape[1], 28), (18, 24, 34), thickness=cv2.FILLED)
    cv2.putText(
        bgr,
        f"Stage 7 Model-Based Decision Overlay ({len(ranked_candidates)} candidates)",
        (10, 19),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (235, 240, 245),
        1,
        cv2.LINE_AA,
    )

    lines: list[str] = []
    for sc in ranked_candidates:
        cand = sc.candidate
        pose = cand.primary_placement_pose
        if pose is not None:
            u, v = _world_to_pixel(np.array(pose, dtype=np.float64), camera_params)
            pt = (int(round(u)), int(round(v)))
            if sc.rejected:
                cv2.drawMarker(bgr, pt, (50, 50, 235), markerType=cv2.MARKER_TILTED_CROSS, markerSize=12, thickness=2)
            elif sc.rank == 1:
                cv2.circle(bgr, pt, 10, (60, 235, 90), 2, cv2.LINE_AA)
                cv2.circle(bgr, pt, 4, (60, 235, 90), -1)
            else:
                cv2.circle(bgr, pt, 7, (235, 200, 60), 2, cv2.LINE_AA)
            cv2.putText(
                bgr,
                f"#{sc.rank}",
                (pt[0] + 8, pt[1] - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                (60, 235, 90) if sc.rank == 1 else (235, 200, 60),
                1,
                cv2.LINE_AA,
            )
        cost_txt = "REJ" if sc.rejected else f"{sc.total_cost:.3f}"
        lines.append(f"#{sc.rank} {cand.candidate_id} cost={cost_txt}")

    if final_observation is not None:
        for obj in final_observation.objects:
            if obj.category.lower() == "cube":
                uo, vo = _world_to_pixel(np.array(obj.position_world, dtype=np.float64), camera_params)
                cv2.drawMarker(
                    bgr,
                    (int(round(uo)), int(round(vo))),
                    (0, 255, 255),
                    markerType=cv2.MARKER_DIAMOND,
                    markerSize=10,
                    thickness=2,
                )

    if lines:
        shown = lines[:8]
        panel_h = 14 + 17 * len(shown)
        overlay = bgr.copy()
        cv2.rectangle(overlay, (8, 34), (310, 34 + panel_h), (18, 20, 26), cv2.FILLED)
        cv2.addWeighted(overlay, 0.78, bgr, 0.22, 0.0, bgr)
        for idx, txt in enumerate(shown):
            cv2.putText(bgr, txt, (14, 50 + idx * 17), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (235, 240, 245), 1, cv2.LINE_AA)

    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def save_stage7_decision_visualization(
    output_path: Path | str,
    rgb: np.ndarray,
    camera_params: CameraParameters,
    ranked_candidates: list[Any],
    final_observation: Any | None = None,
) -> Path:
    rendered = render_stage7_decision_overlay(rgb, camera_params, ranked_candidates, final_observation)
    out = Path(output_path).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), cv2.cvtColor(rendered, cv2.COLOR_RGB2BGR))
    return out
