"""Page 1 — RoboMind AI System Overview."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from dashboard.components import (
    render_architecture_pipeline,
    render_metric_row,
    render_section_header,
)
from dashboard.services.dashboard_service import DashboardService
from dashboard.utils import format_cm, format_metric, format_mm, format_pct


def render_page(dashboard_svc: DashboardService) -> None:
    """Render Page 1 (Overview) using real configs, evaluation reports, and logs."""
    st.markdown("## System Overview")
    ov = dashboard_svc.get_system_overview(collect_tests=True)
    sm = ov["system_metrics"]
    mp = ov["model_performance"]
    rp = ov["robotics_performance"]

    render_section_header("A. System Architecture & Capabilities")
    render_metric_row(
        [
            ("Completed Stages", format_metric(sm.get("completed_stages"), "{:.0f}"), "Stages 0–8"),
            ("Automated Tests", format_metric(sm.get("total_automated_tests"), "{:,}"), "pytest collection"),
            ("World Model Ensemble", format_metric(sm.get("ensemble_members"), "{:.0f}"), "PyTorch MLP members"),
            ("Physics Transitions", format_metric(sm.get("physics_transitions"), "{:,}"), "Offline MuJoCo dataset"),
            ("Actions Supported", format_metric(sm.get("supported_primitive_actions"), "{:.0f}"), f"{sm.get('supported_task_action_types', 'N/A')} NLU intents"),
            ("Spatial Relations", format_metric(sm.get("supported_spatial_relations"), "{:.0f}"), f"{sm.get('supported_relative_directions', 'N/A')} directions"),
        ]
    )

    render_section_header("B. Model Performance (Stage 6 Saved Evaluation)")
    mae_mm = format_mm(mp.get("position_mae_m"))
    rmse_mm = format_mm(mp.get("position_rmse_m"))
    lat_ms = format_metric(mp.get("cuda_single_step_mean_ms"), "{:.2f}", " ms")
    pers_delta = (
        f"+{format_pct(mp.get('mae_vs_persistence_pct'), is_already_pct=True)}"
        if mp.get("mae_vs_persistence_pct") is not None
        else None
    )
    cv_delta = (
        f"{format_pct(mp.get('mae_vs_constant_velocity_pct'), is_already_pct=True)} (1-step)"
        if mp.get("mae_vs_constant_velocity_pct") is not None
        else None
    )
    render_metric_row(
        [
            ("World-Model Pos MAE", mae_mm, f"Device: {mp.get('device_used') or 'Unavailable'}"),
            ("World-Model Pos RMSE", rmse_mm, None),
            ("Inference Latency", lat_ms, f"p95: {format_metric(mp.get('cuda_single_step_p95_ms'), '{:.2f}', ' ms')}"),
            ("Persistence MAE", format_mm(mp.get("persistence_mae_m")), pers_delta),
            ("Constant-Vel MAE", format_mm(mp.get("constant_velocity_mae_m")), cv_delta),
        ]
    )

    render_section_header("C. Robotics Performance (Stage 5B & Stage 7 Logs)")
    s5_str = (
        f"{rp['stage5b_success_runs']}/{rp['stage5b_total_runs']}"
        if rp.get("stage5b_total_runs")
        else "Unavailable"
    )
    four_str = (
        f"{rp['four_cube_successes']}/{rp['four_cube_trials']}"
        if rp.get("four_cube_trials")
        else "Unavailable"
    )
    render_metric_row(
        [
            ("Stage 5B Saved Runs", s5_str, "Verified manipulation logs"),
            ("4-Cube Container Trials", four_str, "Multi-object placement"),
            ("Stage 7 Paired Success", format_pct(rp.get("stage7_model_based_success_rate")), f"{rp.get('stage7_paired_trials') or 'N/A'} paired trials"),
            ("Baseline Paired Success", format_pct(rp.get("stage7_baseline_success_rate")), f"Stops: {rp.get('stage7_baseline_safety_stops', 'N/A')}"),
            ("Stage 7 Safety Stops", format_metric(rp.get("stage7_model_based_safety_stops"), "{:.0f}"), "Authoritative SafetyMonitor"),
            ("Recovery Attempts", format_metric(rp.get("stage7_recovery_attempts"), "{:.0f}"), f"Success: {format_pct(rp.get('stage7_recovery_success_rate'))}"),
        ]
    )

    render_section_header("D. System Pipeline Architecture")
    render_architecture_pipeline()

    render_section_header("E. Recent Execution History")
    history = ov["recent_history"]
    if not history:
        st.info("No saved execution logs found in artifacts/stage5b, artifacts/stage7, or artifacts/stage8.")
        return
    rows = [
        {
            "ID": r.record_id,
            "Stage": r.source_stage,
            "Timestamp": r.timestamp_iso,
            "Instruction": r.instruction,
            "Mode": r.planning_mode,
            "Status": r.status,
            "Tasks": f"{r.completed_tasks}/{r.total_tasks}",
            "Safety Stops": r.safety_stops,
            "Recoveries": r.recovery_attempts,
            "Duration (s)": r.total_execution_time_s,
        }
        for r in history
    ]
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
