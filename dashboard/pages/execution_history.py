"""Page 7 — Searchable Execution History & Individual Record Inspector."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from dashboard.components import render_metric_row, render_section_header, render_status_pill
from dashboard.services.artifact_service import ArtifactService


def render_page(artifact_svc: ArtifactService) -> None:
    """Render Page 7 (Execution History) preserving successes, partials, and failures."""
    st.markdown("## Execution History & Audit Trail")
    st.caption(
        "Searchable archive of Stage 5B, Stage 7, and Stage 8 dashboard runs. "
        "All failures, safety stops, and partial completions are preserved."
    )

    records = artifact_svc.load_execution_history()
    if not records:
        st.info("No execution logs found under artifacts/stage5b, artifacts/stage7, or artifacts/stage8/executions.")
        return

    f1, f2, f3 = st.columns([1.8, 1.0, 1.0])
    query = f1.text_input("Search by ID or Instruction", value="", placeholder="e.g. cube, exec_, dec_").strip().lower()
    stage_filter = f2.multiselect("Source Stage", options=sorted({r.source_stage for r in records}), default=[])
    status_filter = f3.multiselect("Status", options=sorted({r.status for r in records}), default=[])

    filtered = [
        r
        for r in records
        if (not query or query in r.record_id.lower() or query in r.instruction.lower())
        and (not stage_filter or r.source_stage in stage_filter)
        and (not status_filter or r.status in status_filter)
    ]

    rows = [
        {
            "Execution ID": r.record_id,
            "Stage": r.source_stage,
            "Timestamp": r.timestamp_iso,
            "Original Instruction": r.instruction,
            "Planning Mode": r.planning_mode,
            "Selected Objects": ", ".join(r.selected_objects) or "None",
            "Status": r.status,
            "Completed Actions": r.completed_actions_count,
            "Safety Stops": r.safety_stops,
            "Recovery Attempts": r.recovery_attempts,
            "Verification": (
                "PASSED" if r.verification_passed is True else ("FAILED" if r.verification_passed is False else "Unavailable")
            ),
            "Time (s)": r.total_execution_time_s,
        }
        for r in filtered
    ]
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    if not filtered:
        st.warning("No execution records match the active filters.")
        return

    render_section_header("Individual Execution Inspector")
    chosen_idx = st.selectbox(
        "Select Record to Inspect",
        options=range(len(filtered)),
        format_func=lambda i: f"{filtered[i].record_id} [{filtered[i].status}] — {filtered[i].instruction[:60]}",
    )
    rec = filtered[chosen_idx]
    raw = rec.raw_payload

    render_status_pill(f"{rec.source_stage} | {rec.status}", tone="ok" if rec.success else "err")
    render_metric_row(
        [
            ("Execution ID", rec.record_id, rec.source_stage),
            ("Tasks Completed", f"{rec.completed_tasks}/{rec.total_tasks}", f"Actions: {rec.completed_actions_count}"),
            ("Safety Stops", str(rec.safety_stops), f"Recoveries: {rec.recovery_attempts}"),
            ("Total Time", f"{rec.total_execution_time_s} s" if rec.total_execution_time_s is not None else "Unavailable", None),
        ]
    )

    col_dl, col_path = st.columns([1.0, 2.5])
    col_dl.download_button(
        "Download Record JSON",
        data=artifact_svc.to_json_bytes(raw),
        file_name=f"{rec.record_id}.json",
        mime="application/json",
        width="stretch",
    )
    col_path.caption(f"Artifact Path: `{rec.file_path}`")

    if rec.planning_mode.startswith("Model-Based"):
        pr = raw.get("planning_result") or {}
        er = raw.get("execution_result") or {}
        with st.expander("Plan & Candidate Selection Details", expanded=True):
            st.caption(
                f"Plan ID: `{pr.get('selected_plan_id')}` | Selected Candidate: `{pr.get('selected_candidate_id')}` | "
                f"Candidates Evaluated: `{pr.get('num_candidates_generated')}` | Planning Time: `{pr.get('planning_time_ms')} ms`"
            )
            if pr.get("ranked_candidates"):
                st.dataframe(pd.DataFrame(pr["ranked_candidates"]), width="stretch", hide_index=True)
        with st.expander("Prediction Residuals & Recovery Decisions", expanded=True):
            if er.get("residual_records"):
                st.markdown("**Prediction Residual Log**")
                st.dataframe(pd.DataFrame(er["residual_records"]), width="stretch", hide_index=True)
            else:
                st.caption("No prediction residual records logged.")
            if er.get("recovery_records"):
                st.markdown("**Recovery Decisions**")
                st.dataframe(pd.DataFrame(er["recovery_records"]), width="stretch", hide_index=True)
            else:
                st.caption("No recovery episodes triggered.")
        with st.expander("Task Execution Events & Final Camera Observation"):
            if er.get("reason"):
                st.error(f"Reason / Failure Note: {er['reason']}")
            tresults = er.get("task_results", [])
            obs_rows = []
            for tr in tresults:
                r = tr.get("result", tr) if isinstance(tr, dict) else {}
                if isinstance(r, dict):
                    obs_rows.append(
                        {
                            "Task": tr.get("task_id"),
                            "Object": r.get("object_id"),
                            "Observed Initial XYZ": r.get("observed_initial_pos"),
                            "Observed Final XYZ": r.get("observed_final_pos"),
                            "Placement Error (m)": r.get("placement_error_m"),
                            "Placement Verified": r.get("placement_verified"),
                        }
                    )
            if obs_rows:
                st.dataframe(pd.DataFrame(obs_rows), width="stretch", hide_index=True)
            st.json(tresults)
    else:
        with st.expander("Original Plan, Task Events & Final Camera Observation", expanded=True):
            if raw.get("reason"):
                st.warning(f"Execution Note: {raw['reason']}")
            st.caption(f"Plan ID: `{raw.get('plan_id')}` | Completed Actions: `{len(raw.get('completed_actions', []))}`")
            tresults = raw.get("task_results", [])
            obs_rows = []
            for tr in tresults:
                r = tr.get("result", tr) if isinstance(tr, dict) else {}
                if isinstance(r, dict):
                    obs_rows.append(
                        {
                            "Task": tr.get("task_id"),
                            "Object": r.get("object_id"),
                            "Observed Initial XYZ": r.get("observed_initial_pos"),
                            "Observed Final XYZ": r.get("observed_final_pos"),
                            "Placement Error (m)": r.get("placement_error_m"),
                            "Placement Verified": r.get("placement_verified"),
                        }
                    )
            if obs_rows:
                st.dataframe(pd.DataFrame(obs_rows), width="stretch", hide_index=True)
            st.json(tresults)
