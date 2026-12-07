"""Page 3 — Stage 2 RGB-D Computer Vision & 3D Localization."""

from __future__ import annotations

import streamlit as st

from dashboard.components import (
    render_detected_objects_table,
    render_metric_row,
    render_section_header,
    render_status_pill,
)
from dashboard.services.artifact_service import ArtifactService
from dashboard.services.simulation_service import SessionSimulationContext


def render_page(ctx: SessionSimulationContext, artifact_svc: ArtifactService) -> None:
    """Render Page 3 (Visual Perception) strictly from camera RGB-D detections."""
    st.markdown("## Visual Perception (Camera-Only RGB-D)")
    st.caption(
        "All detections, bounding boxes, and 3D world coordinates below come exclusively from Stage 2 "
        "HSV segmentation + calibrated depth deprojection (`overview` camera). "
        "Simulator ground-truth `qpos` is never used in runtime perception."
    )

    c_btn1, c_btn2, c_btn3, c_badge = st.columns([1, 1, 1.2, 1.5])
    with c_btn1:
        if st.button("REFRESH PERCEPTION", type="primary", width="stretch", disabled=ctx.is_busy):
            ctx.refresh_perception(save_artifacts=False)
            st.toast("Captured fresh RGB-D camera frame and updated Stage 2 detections.")
    with c_btn2:
        if st.button("Save Observation", width="stretch", disabled=ctx.is_busy):
            ctx.refresh_perception(save_artifacts=True)
            st.success("Saved RGB, depth, annotated image, and JSON to artifacts/stage8/perception/.")

    if ctx.latest_scene_obs is None or ctx.latest_cam_obs is None:
        ctx.refresh_perception(save_artifacts=False)

    obs = ctx.latest_scene_obs
    cam_obs = ctx.latest_cam_obs
    assert obs is not None and cam_obs is not None

    with c_btn3:
        st.download_button(
            "Export Observation JSON",
            data=artifact_svc.to_json_bytes(obs.to_dict()),
            file_name=f"scene_observation_{ctx.session_id}.json",
            mime="application/json",
            width="stretch",
        )
    with c_badge:
        render_status_pill(
            f"Captured Frame t={obs.timestamp:.3f}s | {len(obs.objects)} detections",
            tone="ok" if obs.objects else "warn",
        )

    render_metric_row(
        [
            ("Detected Objects", str(len(obs.objects)), f"Resolution: {obs.image_width}x{obs.image_height}"),
            ("Pipeline Latency", f"{obs.processing_time_ms:.2f} ms", "HSV + Depth"),
            ("Mean Score", f"{sum(o.detection_score for o in obs.objects)/max(1, len(obs.objects)):.3f}", "Heuristic visibility score"),
            ("Camera Frame", cam_obs.camera_params.camera_name, f"FOVY: {cam_obs.camera_params.fovy_deg:.1f}°"),
        ]
    )

    col1, col2, col3 = st.columns(3)
    with col1:
        render_section_header("Original RGB Camera")
        st.image(cam_obs.rgb, caption="Overview RGB (uint8)", width="stretch")
    with col2:
        render_section_header("Metric Depth Map (Turbo)")
        if ctx.latest_depth_rgb is not None:
            st.image(ctx.latest_depth_rgb, caption="Depth in meters [0.8m – 3.5m]", width="stretch")
    with col3:
        render_section_header("Annotated Detections")
        if ctx.latest_annotated_rgb is not None:
            st.image(ctx.latest_annotated_rgb, caption="2D BBoxes & Centroids", width="stretch")

    render_section_header("Detected Objects & Estimated 3D World Coordinates")
    render_detected_objects_table(obs)
