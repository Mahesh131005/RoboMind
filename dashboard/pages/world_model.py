"""Page 5 — Predictive World Model Research, Training, Evaluation & Prediction Demo."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from dashboard.components import (
    action_distribution_chart,
    baseline_mae_comparison_chart,
    render_metric_row,
    render_section_header,
    render_status_pill,
    rollout_horizon_chart,
    training_curves_chart,
    uncertainty_static_vs_moving_chart,
)
from dashboard.services.artifact_service import ArtifactService
from dashboard.services.dashboard_service import DashboardService
from dashboard.services.simulation_service import SessionSimulationContext
from dashboard.utils import format_metric, format_mm, format_pct


def render_page(
    ctx: SessionSimulationContext,
    dashboard_svc: DashboardService,
    artifact_svc: ArtifactService,
) -> None:
    """Render Page 5 (World Model Research) from saved Stage 6 checkpoints & reports."""
    st.markdown("## World Model Research")
    render_status_pill(
        "Object-Centric State-Space Dynamics Ensemble (NOT a video-generative model)",
        tone="purple",
    )
    st.caption(
        "Displays saved Stage 6 dataset splits, PyTorch 3-member MLP ensemble training curves, "
        "baseline/rollout evaluation, empirical disagreement diagnostics, and controlled runtime prediction."
    )

    s6 = artifact_svc.load_stage6_artifacts()
    dm = s6.get("dataset_metadata")
    sp = s6.get("split_manifest")
    tm = s6.get("training_metrics")
    ev = s6.get("evaluation_report")

    if not dm or not tm or not ev:
        st.warning("One or more Stage 6 artifacts are missing under artifacts/stage6/; unavailable panels are omitted.")

    # --- A. Dataset ---
    render_section_header("A. Offline Physics Transition Dataset")
    if dm and sp:
        render_metric_row(
            [
                ("Total Transitions", format_metric(dm.get("total_transitions"), "{:,}"), f"Step: {dm.get('horizon_s', 'N/A')} s"),
                ("Total Episodes", format_metric(dm.get("num_episodes"), "{:.0f}"), "Episode-level zero-leak split"),
                ("Train Split", format_metric(sp.get("train_transitions"), "{:,}"), f"{len(sp.get('train_episodes', []))} episodes"),
                ("Validation Split", format_metric(sp.get("val_transitions"), "{:,}"), f"{len(sp.get('val_episodes', []))} episodes"),
                ("Held-Out Test Split", format_metric(sp.get("test_transitions"), "{:,}"), f"{len(sp.get('test_episodes', []))} episodes"),
            ]
        )
        st.plotly_chart(action_distribution_chart(dm), width="stretch")
    else:
        st.info("Dataset metadata or split manifest unavailable.")

    # --- B. Training ---
    render_section_header("B. Three-Member Ensemble Training")
    if tm:
        tcfg = tm.get("training_config") or {}
        mcfg = tm.get("model_config") or {}
        render_metric_row(
            [
                ("Max Epochs", format_metric(tcfg.get("epochs"), "{:.0f}"), f"Early stop patience: {tcfg.get('early_stopping_patience')}"),
                ("Optimizer / LR", f"AdamW ({tcfg.get('learning_rate')})", f"Batch: {tcfg.get('batch_size')}"),
                ("Device Used", str(tm.get("device_used") or "Unavailable"), f"PyTorch {tm.get('torch_version', '')}"),
                ("Params / Member", format_metric(tm.get("parameter_count_per_member"), "{:,}"), f"Dims: {mcfg.get('state_dim')}+{mcfg.get('action_dim')}"),
                ("Mean Best Val Loss", format_metric(tm.get("mean_best_val_loss"), "{:.6f}"), f"Duration: {tm.get('total_training_duration_s', 'N/A')} s"),
            ]
        )
        st.plotly_chart(training_curves_chart(tm), width="stretch")
        mem_rows = [
            {
                "Member Seed": m.get("seed"),
                "Epochs Run": m.get("epochs_run"),
                "Best Epoch": m.get("best_epoch"),
                "Final Train Loss": round(float(m.get("final_train_loss", 0.0)), 6),
                "Best Val Loss": round(float(m.get("best_val_loss", 0.0)), 6),
                "Duration (s)": m.get("duration_s"),
            }
            for m in tm.get("members", [])
        ]
        st.dataframe(pd.DataFrame(mem_rows), width="stretch", hide_index=True)
    else:
        st.info("Training metrics unavailable.")

    # --- C. Evaluation & D. Uncertainty ---
    render_section_header("C. Held-Out Evaluation vs Baselines & Multi-Step Rollouts")
    if ev:
        wm = ev.get("world_model") or {}
        pers = ev.get("persistence_baseline") or {}
        cv = ev.get("constant_velocity_baseline") or {}
        render_metric_row(
            [
                ("WM Pos MAE", format_mm(wm.get("position_mae_m")), f"RMSE: {format_mm(wm.get('position_rmse_m'))}"),
                ("WM Vel MAE", format_metric(wm.get("velocity_mae_m_s"), "{:.4f}", " m/s"), f"RMSE: {format_metric(wm.get('velocity_rmse_m_s'), '{:.4f}', ' m/s')}"),
                ("Persistence MAE", format_mm(pers.get("position_mae_m")), None),
                ("Constant-Vel MAE", format_mm(cv.get("position_mae_m")), None),
            ]
        )
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(baseline_mae_comparison_chart(ev), width="stretch")
        with c2:
            st.plotly_chart(rollout_horizon_chart(ev), width="stretch")

        render_section_header("D. Uncertainty & Disagreement Analysis")
        ue = ev.get("uncertainty_evaluation") or {}
        render_metric_row(
            [
                ("Overall Mean Std", format_mm(ue.get("overall_mean_pos_std_m")), "Ensemble disagreement"),
                ("Moving Mean Std", format_mm(ue.get("moving_mean_pos_std_m")), None),
                ("Static Mean Std", format_mm(ue.get("static_mean_pos_std_m")), None),
                ("High-Unc Fraction", format_pct(ue.get("high_uncertainty_fraction")), None),
            ]
        )
        u1, u2 = st.columns(2)
        with u1:
            st.plotly_chart(uncertainty_static_vs_moving_chart(ev), width="stretch")
        with u2:
            per_cube = wm.get("per_cube_position_mae_m") or {}
            ms = ev.get("multi_step_rollouts") or {}
            per_rows = [
                {"Object": k, "1-Step MAE (mm)": round(float(v) * 1000.0, 4)}
                for k, v in per_cube.items()
            ]
            st.markdown("**Per-Cube 1-Step Position Error**")
            st.dataframe(pd.DataFrame(per_rows), width="stretch", hide_index=True)
            hz_rows = [
                {
                    "Horizon": hk,
                    "Rollouts": hv.get("num_rollouts"),
                    "WM MAE (mm)": round(float(hv.get("world_model_mae_m", 0.0)) * 1000.0, 3),
                    "Cum. Disagreement Std (mm)": round(float(hv.get("mean_cumulative_uncertainty_std_m", 0.0)) * 1000.0, 3),
                }
                for hk, hv in ms.items()
            ]
            st.markdown("**Prediction Horizon vs Uncertainty**")
            st.dataframe(pd.DataFrame(hz_rows), width="stretch", hide_index=True)
    else:
        st.info("Evaluation report unavailable.")

    # --- E. Controlled Prediction Demo ---
    render_section_header("E. Controlled Runtime World-Model Prediction Demo")
    st.caption("Uses saved checkpoints on current session RGB-D observation (never trains automatically).")
    col_obj, col_act, col_hz, col_run = st.columns([1.2, 1.2, 1.0, 1.2])
    subj = col_obj.selectbox("Target Cube", ["cube_red", "cube_blue", "cube_green", "cube_yellow"])
    act_mode = col_act.selectbox("Probe Action", ["LIFT_PROBE", "DESCEND_PROBE", "TRANSPORT_PROBE"])
    hz_steps = col_hz.slider("Horizon (steps x 0.10 s)", min_value=1, max_value=5, value=5)
    run_demo = col_run.button("Run Prediction Demo", type="primary", width="stretch", disabled=ctx.is_busy)

    if run_demo:
        try:
            pred_out = dashboard_svc.run_controlled_world_model_prediction(
                ctx=ctx,
                target_object_id=subj,
                action_mode=act_mode,
                horizon_steps=hz_steps,
            )
            st.session_state["stage8_last_wm_demo"] = pred_out
        except Exception as exc:
            st.error(f"World-model prediction unavailable: {exc}")

    demo = st.session_state.get("stage8_last_wm_demo")
    if demo:
        st.caption(
            f"Source: `{demo['observation_source']}` | Device: `{demo['device_used']}` | "
            f"Initial Observed XYZ: `{demo['current_observed_xyz']}`"
        )
        st.dataframe(pd.DataFrame(demo["trajectory"]), width="stretch", hide_index=True)
        st.download_button(
            "Export World-Model Prediction JSON",
            data=artifact_svc.to_json_bytes(demo),
            file_name=f"wm_prediction_{demo['target_object_id']}.json",
            mime="application/json",
        )
