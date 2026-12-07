"""Dark-theme Plotly charts for world-model diagnostics and robotics benchmarks."""

from __future__ import annotations

from typing import Any

import plotly.graph_objects as go

_BG = "#141b24"
_GRID = "#263244"
_TEXT = "#e2e8f0"
_BLUE = "#3b82f6"
_PURPLE = "#8b5cf6"
_CYAN = "#06b6d4"
_GREEN = "#22c55e"
_AMBER = "#f59e0b"


def _apply_dark_layout(fig: go.Figure, title: str, x_title: str, y_title: str) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color=_TEXT)),
        paper_bgcolor=_BG,
        plot_bgcolor=_BG,
        font=dict(color=_TEXT, size=12),
        xaxis=dict(title=x_title, gridcolor=_GRID, zerolinecolor=_GRID),
        yaxis=dict(title=y_title, gridcolor=_GRID, zerolinecolor=_GRID),
        margin=dict(l=48, r=20, t=42, b=42),
        legend=dict(bgcolor="rgba(20,27,36,0.7)", bordercolor=_GRID, borderwidth=1),
    )
    return fig


def training_curves_chart(training_metrics: dict[str, Any]) -> go.Figure:
    """Plot Stage 6 training and validation loss curves across all 3 ensemble members."""
    fig = go.Figure()
    palette = [_BLUE, _PURPLE, _CYAN]
    for idx, mem in enumerate(training_metrics.get("members", [])):
        seed = mem.get("seed", idx)
        tr = mem.get("train_loss_curve", [])
        va = mem.get("val_loss_curve", [])
        ep_t = list(range(1, len(tr) + 1))
        ep_v = list(range(1, len(va) + 1))
        col = palette[idx % len(palette)]
        fig.add_trace(go.Scatter(x=ep_t, y=tr, mode="lines", name=f"Train (seed {seed})", line=dict(color=col, width=2)))
        fig.add_trace(
            go.Scatter(x=ep_v, y=va, mode="lines", name=f"Val (seed {seed})", line=dict(color=col, width=1.6, dash="dash"))
        )
    return _apply_dark_layout(fig, "Ensemble Training & Validation Loss Curves", "Epoch", "Smooth-L1 Loss")


def baseline_mae_comparison_chart(eval_report: dict[str, Any]) -> go.Figure:
    """Compare Stage 6 1-step Position MAE vs Persistence and Constant-Velocity baselines."""
    wm = (eval_report.get("world_model") or {}).get("position_mae_m")
    pers = (eval_report.get("persistence_baseline") or {}).get("position_mae_m")
    cv = (eval_report.get("constant_velocity_baseline") or {}).get("position_mae_m")
    labels = ["World Model Ensemble", "Persistence Baseline", "Constant-Velocity Baseline"]
    vals_mm = [
        (wm * 1000.0) if wm is not None else 0.0,
        (pers * 1000.0) if pers is not None else 0.0,
        (cv * 1000.0) if cv is not None else 0.0,
    ]
    fig = go.Figure(
        go.Bar(
            x=labels,
            y=vals_mm,
            marker_color=[_BLUE, _AMBER, _PURPLE],
            text=[f"{v:.3f} mm" for v in vals_mm],
            textposition="auto",
        )
    )
    return _apply_dark_layout(fig, "One-Step Position MAE (0.10 s Horizon)", "Model", "Position MAE (mm)")


def rollout_horizon_chart(eval_report: dict[str, Any]) -> go.Figure:
    """Compare multi-step open-loop rollout error across 0.10 s, 0.20 s, and 0.50 s."""
    ms = eval_report.get("multi_step_rollouts") or {}
    horizons = list(ms.keys())
    wm_mm = [float(ms[h].get("world_model_mae_m", 0.0)) * 1000.0 for h in horizons]
    cv_mm = [float(ms[h].get("constant_velocity_mae_m", 0.0)) * 1000.0 for h in horizons]
    p_mm = [float(ms[h].get("persistence_mae_m", 0.0)) * 1000.0 for h in horizons]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=horizons, y=wm_mm, mode="lines+markers", name="World Model Ensemble", line=dict(color=_BLUE, width=2.5)))
    fig.add_trace(go.Scatter(x=horizons, y=cv_mm, mode="lines+markers", name="Constant Velocity", line=dict(color=_PURPLE, width=2)))
    fig.add_trace(go.Scatter(x=horizons, y=p_mm, mode="lines+markers", name="Persistence", line=dict(color=_AMBER, width=2, dash="dot")))
    return _apply_dark_layout(fig, "Multi-Step Open-Loop Rollout Error vs Horizon", "Horizon", "Position MAE (mm)")


def uncertainty_static_vs_moving_chart(eval_report: dict[str, Any]) -> go.Figure:
    """Plot empirical ensemble disagreement for overall, moving, and static transitions."""
    ue = eval_report.get("uncertainty_evaluation") or {}
    cats = ["Overall Mean", "Moving Transitions", "Static Transitions"]
    vals_mm = [
        float(ue.get("overall_mean_pos_std_m", 0.0)) * 1000.0,
        float(ue.get("moving_mean_pos_std_m", 0.0)) * 1000.0,
        float(ue.get("static_mean_pos_std_m", 0.0)) * 1000.0,
    ]
    fig = go.Figure(
        go.Bar(
            x=cats,
            y=vals_mm,
            marker_color=[_CYAN, _PURPLE, _BLUE],
            text=[f"{v:.3f} mm" for v in vals_mm],
            textposition="auto",
        )
    )
    return _apply_dark_layout(fig, "Empirical Ensemble Disagreement (Pos Std)", "Subset", "Disagreement Std (mm)")


def action_distribution_chart(dataset_meta: dict[str, Any]) -> go.Figure:
    """Plot collected MuJoCo transitions per primitive action category."""
    counts = dataset_meta.get("action_category_counts") or {}
    cats = list(counts.keys())
    vals = [counts[c] for c in cats]
    fig = go.Figure(
        go.Bar(
            x=cats,
            y=vals,
            marker_color=_BLUE,
            text=[str(v) for v in vals],
            textposition="auto",
        )
    )
    return _apply_dark_layout(fig, "Dataset Transitions by Action Category", "Primitive Action", "Transitions")


def paired_benchmark_chart(paired_report: dict[str, Any]) -> go.Figure:
    """Plot Stage 4+5B Baseline vs Stage 7 Model-Based benchmark success & safety stops."""
    summary = paired_report.get("summary") or {}
    base = summary.get("baseline_stage4_5b") or {}
    mb = summary.get("model_based_stage7") or {}

    metrics = ["Success Rate (%)", "Safety Stops (count)", "Mean Cam Error (cm)"]
    b_vals = [
        float(base.get("success_rate", 0.0)) * 100.0 if base else 0.0,
        float(base.get("total_safety_stops", 0)) if base else 0.0,
        float(base.get("mean_camera_placement_error_m", 0.0)) * 100.0 if base and base.get("mean_camera_placement_error_m") is not None else 0.0,
    ]
    m_vals = [
        float(mb.get("success_rate", 0.0)) * 100.0 if mb else 0.0,
        float(mb.get("total_safety_stops", 0)) if mb else 0.0,
        float(mb.get("mean_camera_placement_error_m", 0.0)) * 100.0 if mb and mb.get("mean_camera_placement_error_m") is not None else 0.0,
    ]
    fig = go.Figure()
    if base:
        fig.add_trace(go.Bar(name="Stage 4+5B Baseline", x=metrics, y=b_vals, marker_color=_AMBER))
    if mb:
        fig.add_trace(go.Bar(name="Stage 7 Model-Based", x=metrics, y=m_vals, marker_color=_GREEN))
    fig.update_layout(barmode="group")
    return _apply_dark_layout(fig, "Baseline vs Stage 7 Benchmark Metrics", "Metric", "Value")
