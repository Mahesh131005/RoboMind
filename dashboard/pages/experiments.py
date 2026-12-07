"""Page 6 — Benchmarks, Paired Experiments & Configurable Experiment Runner."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from dashboard.components import (
    paired_benchmark_chart,
    render_metric_row,
    render_section_header,
)
from dashboard.services.artifact_service import ArtifactService
from dashboard.services.experiment_service import ExperimentService
from dashboard.utils import (
    format_cm,
    format_metric,
    format_pct,
    validate_experiment_params,
    wilson_confidence_interval,
)


def _format_ci(successes: int | None, total: int | None) -> str:
    if successes is None or not total:
        return "Unavailable"
    ci = wilson_confidence_interval(int(successes), int(total))
    if ci is None:
        return "Unavailable"
    return f"95% Wilson CI: [{ci[0]*100:.1f}%, {ci[1]*100:.1f}%]"


def render_page(artifact_svc: ArtifactService, exp_svc: ExperimentService) -> None:
    """Render Page 6 (Experiments & Benchmarks) with honest CIs and safe experiment runner."""
    st.markdown("## Experiments & Benchmarks")

    s7_report = artifact_svc.load_stage7_paired_report()
    custom_reports = artifact_svc.list_stage8_experiments()

    choices: list[tuple[str, dict]] = []
    if s7_report:
        choices.append((f"Canonical Stage 7 Paired Suite ({s7_report.get('num_paired_trials', 0)} trials)", s7_report))
    for cr in custom_reports:
        choices.append((f"Custom Run {cr.get('experiment_id', cr.get('_file_name'))} ({cr.get('num_paired_trials', 0)} trials)", cr))

    if not choices:
        st.warning("No saved paired benchmark reports found.")
        return

    sel_idx = st.selectbox("Select Saved Benchmark Report", options=range(len(choices)), format_func=lambda i: choices[i][0])
    rep = choices[sel_idx][1]

    n_trials = int(rep.get("num_paired_trials") or len(rep.get("trials", [])))
    summary = rep.get("summary") or {}
    base = summary.get("baseline_stage4_5b") or {}
    mb = summary.get("model_based_stage7") or {}

    if n_trials <= 20:
        st.info(
            f"Showing n = {n_trials} paired MuJoCo trials. Small-sample Wilson confidence intervals are wide; "
            "this benchmark demonstrates regression reliability and targeted recovery behavior rather than "
            "statistically conclusive large-sample superiority."
        )

    render_section_header("Comparison Summary & Confidence Intervals")
    render_metric_row(
        [
            ("Trials Count (n)", str(n_trials), "Equivalent initial setup per trial"),
            (
                "Baseline Success",
                format_pct(base.get("success_rate")),
                _format_ci(base.get("success_count"), base.get("trials") or n_trials) if base else None,
            ),
            (
                "Model-Based Success",
                format_pct(mb.get("success_rate")),
                _format_ci(mb.get("success_count"), mb.get("trials") or n_trials) if mb else None,
            ),
            ("Baseline Safety Stops", format_metric(base.get("total_safety_stops"), "{:.0f}") if base else "N/A", None),
            ("Stage 7 Safety Stops", format_metric(mb.get("total_safety_stops"), "{:.0f}") if mb else "N/A", None),
            ("Recovery Attempts", format_metric(mb.get("total_recovery_attempts"), "{:.0f}") if mb else "N/A", None),
        ]
    )

    render_metric_row(
        [
            ("Baseline Mean Err", format_cm(base.get("mean_camera_placement_error_m")) if base else "N/A", None),
            ("Stage 7 Mean Err", format_cm(mb.get("mean_camera_placement_error_m")) if mb else "N/A", None),
            ("Baseline Plan Time", format_metric(base.get("mean_planning_time_ms"), "{:.2f}", " ms") if base else "N/A", None),
            ("Stage 7 Plan Time", format_metric(mb.get("mean_planning_time_ms"), "{:.2f}", " ms") if mb else "N/A", None),
            ("Stage 7 Residual", format_cm(mb.get("mean_prediction_residual_m")) if mb else "N/A", None),
        ]
    )

    st.plotly_chart(paired_benchmark_chart(rep), width="stretch")

    render_section_header("Individual Trial Results")
    rows = []
    for tr in rep.get("trials", []):
        b = tr.get("baseline_stage4_5b") or {}
        m = tr.get("model_based_stage7") or {}
        rows.append(
            {
                "Trial ID": tr.get("trial_id"),
                "Category": tr.get("category"),
                "Disturbance": tr.get("disturbance_mode"),
                "Baseline Status": b.get("status", "N/A"),
                "Baseline Err (cm)": round(b["camera_placement_error_m"] * 100, 3) if b.get("camera_placement_error_m") is not None else None,
                "Stage 7 Status": m.get("status", "N/A"),
                "Stage 7 Candidate": m.get("selected_candidate", "N/A"),
                "Stage 7 Err (cm)": round(m["camera_placement_error_m"] * 100, 3) if m.get("camera_placement_error_m") is not None else None,
                "Recoveries": m.get("recovery_attempts", 0),
                "Stops (B/M)": f"{b.get('safety_stops', '-')}/{m.get('safety_stops', '-')}",
            }
        )
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    e1, e2, e3 = st.columns(3)
    with e1:
        st.download_button(
            "Download Benchmark JSON",
            data=artifact_svc.to_json_bytes(rep),
            file_name=f"{rep.get('experiment_id', 'paired_benchmark')}.json",
            mime="application/json",
            width="stretch",
        )
    with e2:
        st.download_button(
            "Download Summary CSV",
            data=artifact_svc.benchmark_summary_to_csv_bytes(rep),
            file_name="experiment_summary.csv",
            mime="text/csv",
            width="stretch",
        )
    with e3:
        st.download_button(
            "Download Trial Comparison CSV",
            data=artifact_svc.benchmark_trials_to_csv_bytes(rep),
            file_name="benchmark_comparison.csv",
            mime="text/csv",
            width="stretch",
        )

    # --- Configurable Experiment Runner ---
    render_section_header("Run New Controlled Experiment (Saved Separately)")
    c1, c2, c3, c4 = st.columns(4)
    cat = c1.selectbox(
        "Task Category",
        [
            "next_to",
            "left_right",
            "nearest_object",
            "container_single",
            "stacking",
            "container_multi_object",
            "occupied_slot_recovery",
            "displaced_object_recovery",
            "mixed_paired_suite",
        ],
    )
    n_run = int(c2.number_input("Number of Trials", min_value=1, max_value=10, value=2, step=1))
    method = c3.selectbox("Evaluation Method", ["paired", "model_based_stage7", "baseline_stage4_5b"])
    seed0 = int(c4.number_input("Random Seed Start", min_value=0, max_value=999999, value=2026, step=1))

    st.info(
        f"Planned Experiment Configuration -> Category: `{cat}` | Trials: `{n_run}` | Method: `{method}` | "
        f"Seeds: `{seed0}..{seed0 + n_run - 1}` | Output: `artifacts/stage8/experiments/` (will not overwrite Stage 7 report)."
    )
    if st.button("START EXPERIMENT", type="primary"):
        ok, err = validate_experiment_params(n_run, seed0)
        if not ok:
            st.error(err)
        else:
            with st.spinner("Running isolated MuJoCo experiment trials (this may take ~15–60s)..."):
                out = exp_svc.run_custom_experiment(cat, n_run, method, seed0)
            st.success(f"Experiment `{out['experiment_id']}` complete and saved to `{out['_file_path']}`.")
            st.rerun()
