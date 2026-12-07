"""Page 4 — Natural Language Instruction Console, Plan Preview & Explicit Execution."""

from __future__ import annotations

import streamlit as st

from dashboard.components import (
    render_candidate_comparison_table,
    render_metric_row,
    render_section_header,
    render_status_pill,
)
from dashboard.services.artifact_service import ArtifactService
from dashboard.services.simulation_service import SessionSimulationContext
from dashboard.utils import validate_instruction_text
from language.schemas import ParseStatus
from world_model.visualization import render_stage7_decision_overlay


def render_page(ctx: SessionSimulationContext, artifact_svc: ArtifactService) -> None:
    """Render Page 4 (NL & Task Planning Console) with strict preview-before-execute safety."""
    st.markdown("## Natural Language & Task Planning Console")
    st.caption(
        "Preview instructions safely using RGB-D perception before any robot motion occurs. "
        "Manipulation executes ONLY when you explicitly click **EXECUTE PLAN**."
    )

    with st.container():
        instr = st.text_input(
            "Natural-Language Instruction",
            value=ctx.last_instruction,
            placeholder='e.g. "Move the red cube next to the blue cube" or "Put all cubes inside the container"',
        )
        col_mode, col_ex = st.columns([1.2, 1.8])
        with col_mode:
            mode = st.radio(
                "Planning & Execution Mode",
                options=["Model-Based (Stage 7)", "Geometric Baseline (Stage 4+5B)"],
                index=0 if ctx.last_planning_mode == "Model-Based (Stage 7)" else 1,
                horizontal=True,
            )
        with col_ex:
            preset = st.selectbox(
                "Example Instructions",
                options=[
                    "(Keep custom text above)",
                    "Move the red cube next to the blue cube",
                    "Move the blue cube to the right of the green cube",
                    "Move the nearest object to the left",
                    "Place the red cube on top of the blue cube",
                    "Pick up the yellow cube and place it inside the container",
                    "Put all cubes inside the container",
                ],
            )
            if preset != "(Keep custom text above)":
                instr = preset

    b1, b2, b3 = st.columns(3)
    preview_clicked = b1.button("PREVIEW PLAN", type="primary", width="stretch", disabled=ctx.is_busy)
    execute_clicked = b2.button("EXECUTE PLAN", width="stretch", disabled=ctx.is_busy)
    reset_clicked = b3.button("RESET SIMULATION", width="stretch", disabled=ctx.is_busy)

    if reset_clicked:
        ctx.reset_simulation()
        st.success("Simulation reset cleanly.")
        st.rerun()

    if preview_clicked:
        ok, err = validate_instruction_text(instr)
        if not ok:
            st.error(err)
        else:
            with st.spinner("Running Stage 3 NLU + Stage 4/7 Planning Preview..."):
                ctx.preview_instruction(instr.strip(), mode=mode)

    if execute_clicked:
        ok, err = validate_instruction_text(instr)
        if not ok:
            st.error(err)
        else:
            with st.spinner(f"Executing manipulation via {mode}..."):
                try:
                    ctx.execute_instruction(instr.strip(), mode=mode, save_log=True)
                    st.toast("Execution finished and snapshot refreshed.")
                except Exception as exc:
                    st.error(f"Execution failed safely: {exc}")

    # Display latest plan preview
    prev = ctx.latest_preview
    if prev is not None:
        render_section_header("Plan Preview")
        pr = prev.parse_result
        render_status_pill(f"Parse: {pr.status.value}", tone="ok" if pr.status == ParseStatus.SUCCESS else "err")

        if pr.intent is not None:
            dest = pr.intent.destination
            subj_names = pr.intent.subject.resolved_object_ids or (
                [pr.intent.subject.description] if pr.intent.subject.description else []
            )
            dest_ids = dest.target_selector.resolved_object_ids if (dest and dest.target_selector) else []
            dest_name = (
                ", ".join(dest_ids)
                if dest_ids
                else (dest.target_selector.description if dest and dest.target_selector else None)
            )
            rel_label = (
                dest.spatial_relation.value
                if dest and dest.spatial_relation
                else (dest.relative_direction.value if dest and dest.relative_direction else "N/A")
            )
            render_metric_row(
                [
                    ("Action Intent", pr.intent.action.value, f"{prev.planning_time_ms:.1f} ms planning"),
                    ("Subject Object(s)", ", ".join(subj_names) or "N/A", None),
                    ("Destination Object", dest_name or "Relative / None", None),
                    ("Spatial Relation", rel_label, dest.reference_frame.value if dest else None),
                ]
            )
        else:
            st.warning(pr.clarification_message or pr.error_message or "Could not parse instruction.")

        if prev.model_based_result is not None:
            mb = prev.model_based_result
            sel = mb.selected_candidate
            render_metric_row(
                [
                    ("Planner Status", mb.status.value, None),
                    ("Candidates Evaluated", str(len(mb.ranked_candidates)), None),
                    ("Selected Candidate", sel.candidate.candidate_id if sel else "None", sel.candidate.strategy if sel else None),
                    ("Selected Cost", f"{sel.total_cost:.4f}" if sel and not sel.rejected else "N/A", None),
                ]
            )
            render_candidate_comparison_table(mb.ranked_candidates, mb.evaluations)
            if ctx.latest_cam_obs is not None and mb.ranked_candidates:
                overlay = render_stage7_decision_overlay(
                    ctx.latest_cam_obs.rgb,
                    ctx.latest_cam_obs.camera_params,
                    mb.ranked_candidates,
                )
                st.image(overlay, caption="Stage 7 Candidate Targets & Ranked Decision Overlay", width="stretch")
        elif prev.baseline_plan is not None:
            bp = prev.baseline_plan
            st.info(f"Geometric Baseline Plan Status: `{bp.status.value}` | Tasks: `{len(bp.tasks)}` | `{bp.plan_id}`")
            for t in bp.tasks:
                st.caption(
                    f"- `{t.task_id}`: pick `{t.subject_object_id}` -> place `{t.placement_pose.as_tuple() if t.placement_pose else 'None'}`"
                )

        d1, d2 = st.columns(2)
        with d1:
            st.download_button(
                "Export Parsed Command JSON",
                data=artifact_svc.to_json_bytes(pr.to_dict()),
                file_name="parsed_command.json",
                mime="application/json",
                width="stretch",
            )
        with d2:
            plan_payload = (
                prev.model_based_result.to_dict()
                if prev.model_based_result is not None
                else (prev.baseline_plan.to_dict() if prev.baseline_plan is not None else {})
            )
            st.download_button(
                "Export Action Plan JSON",
                data=artifact_svc.to_json_bytes(plan_payload),
                file_name="action_plan.json",
                mime="application/json",
                width="stretch",
            )

    # Display latest execution outcome
    ex = ctx.latest_execution
    if ex is not None:
        render_section_header("Latest Explicit Execution Result")
        render_status_pill(f"{ex['mode']} -> {ex['status']}", tone="ok" if ex["success"] else "err")
        render_metric_row(
            [
                ("Record ID", ex["record_id"], None),
                ("Status", ex["status"], None),
                ("Tasks Completed", f"{ex['completed_tasks']}/{ex['total_tasks']}", None),
                ("Log Saved", "Yes" if ex.get("log_path") else "Memory only", None),
            ]
        )
        if ex.get("reason"):
            st.caption(f"Details: {ex['reason']}")
        col_img, col_dl = st.columns([1.8, 1.0])
        with col_img:
            if ctx.latest_annotated_rgb is not None:
                st.image(ctx.latest_annotated_rgb, caption="Post-Execution Camera Verification View", width="stretch")
        with col_dl:
            st.download_button(
                "Export Execution Report JSON",
                data=artifact_svc.to_json_bytes(ex["payload"]),
                file_name=f"{ex['record_id']}.json",
                mime="application/json",
                width="stretch",
            )
