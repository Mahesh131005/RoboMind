"""Tabular display components for detected objects and ranked candidate plans."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from perception.scene_understanding import SceneObservation


def detected_objects_dataframe(scene_obs: SceneObservation | None) -> pd.DataFrame:
    """Convert runtime SceneObservation into a clean DataFrame (no simulator ground truth)."""
    if scene_obs is None or not scene_obs.objects:
        return pd.DataFrame(
            columns=[
                "Object ID",
                "Category",
                "Color",
                "Pixel BBox (x,y,w,h)",
                "Centroid (px)",
                "Est. World XYZ (m)",
                "Pixel Area",
                "Score",
            ]
        )
    rows = []
    for o in scene_obs.objects:
        rows.append(
            {
                "Object ID": o.object_id,
                "Category": o.category,
                "Color": o.color,
                "Pixel BBox (x,y,w,h)": str(o.bbox),
                "Centroid (px)": f"({o.centroid_pixel[0]:.1f}, {o.centroid_pixel[1]:.1f})",
                "Est. World XYZ (m)": f"({o.position_world[0]:.4f}, {o.position_world[1]:.4f}, {o.position_world[2]:.4f})",
                "Pixel Area": int(o.mask_area),
                "Score": round(float(o.detection_score), 3),
            }
        )
    return pd.DataFrame(rows)


def render_detected_objects_table(scene_obs: SceneObservation | None) -> None:
    """Render runtime Stage 2 object detection table."""
    df = detected_objects_dataframe(scene_obs)
    if df.empty:
        st.info("No detected objects available in the current camera observation.")
        return
    st.dataframe(df, width="stretch", hide_index=True)


def render_candidate_comparison_table(ranked_candidates: list[Any], evaluations: list[Any]) -> None:
    """Render Stage 7 candidate risk-scoring and world-model evaluation table."""
    if not ranked_candidates:
        st.info("No candidate plans available.")
        return
    eval_map = {e.candidate_id: e for e in evaluations}
    rows = []
    for sc in ranked_candidates:
        c = sc.candidate
        ev = eval_map.get(c.candidate_id)
        rows.append(
            {
                "Rank": sc.rank,
                "Candidate ID": c.candidate_id,
                "Strategy": c.strategy,
                "Target XYZ": (
                    f"({c.primary_placement_pose[0]:.3f}, {c.primary_placement_pose[1]:.3f}, {c.primary_placement_pose[2]:.3f})"
                    if c.primary_placement_pose
                    else "N/A"
                ),
                "Geom Feasible": "PASS" if c.is_geometrically_feasible else "FAIL",
                "Policy Method": ev.prediction_method_used if ev else "Unavailable",
                "Collision Risk": round(ev.predicted_collision_risk, 3) if ev else None,
                "Uncertainty (mm)": round(ev.uncertainty_score * 1000.0, 3) if ev else None,
                "Total Cost": "REJECTED" if sc.rejected else round(sc.total_cost, 4),
                "Selected": "YES" if sc.rank == 1 and not sc.rejected else "",
            }
        )
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
