"""Page 2 — MuJoCo 3D Simulation Inspector & Session Controls."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from dashboard.components import render_metric_row, render_section_header, render_status_pill
from dashboard.services.simulation_service import (
    SUPPORTED_CAMERA_VIEWS,
    SessionSimulationContext,
)


def render_page(ctx: SessionSimulationContext) -> None:
    """Render Page 2 (Robot Simulator) backed by an isolated MuJoCo session."""
    st.markdown("## Robot Simulator")
    st.caption(
        "Each Streamlit session owns an isolated MuJoCo `MjModel` + `MjData` physics environment "
        "(Franka Panda 7-DoF arm, table, 4 dynamic cubes, container). "
        "Frames below are rendered on demand via MuJoCo's offscreen `Renderer` (not continuous live streaming video)."
    )

    summary = ctx.get_robot_and_sim_summary()
    render_status_pill(
        f"Snapshot Frame | View: {SUPPORTED_CAMERA_VIEWS[summary['camera_view']]['label']} | t={summary['last_captured_sim_time_s']:.3f}s",
        tone="info",
    )

    col_ctrl, col_view = st.columns([1.05, 1.95])
    with col_ctrl:
        render_section_header("Simulation Controls")
        view_keys = list(SUPPORTED_CAMERA_VIEWS.keys())
        current_idx = view_keys.index(ctx.selected_camera_view) if ctx.selected_camera_view in view_keys else 0
        chosen_view = st.selectbox(
            "Camera Viewpoint",
            options=view_keys,
            index=current_idx,
            format_func=lambda k: SUPPORTED_CAMERA_VIEWS[k]["label"],
        )

        c1, c2 = st.columns(2)
        with c1:
            if st.button("Capture View", width="stretch", type="primary", disabled=summary["is_busy"]):
                ctx.capture_camera_view(chosen_view)
                st.rerun()
        with c2:
            if st.button("Reset Sim", width="stretch", disabled=summary["is_busy"]):
                ctx.reset_simulation()
                st.rerun()

        if st.button("Move Robot to Safe Home", width="stretch", disabled=summary["is_busy"]):
            res = ctx.move_to_safe_home()
            if res["success"]:
                st.success(f"Moved to safe home (err={res['position_error_m']:.4f} m).")
            else:
                st.warning(f"Home motion finished with status {res['status']}.")
            st.rerun()

        st.markdown("---")
        render_section_header("Simulation State")
        render_metric_row(
            [
                ("Sim Time", f"{summary['simulation_time_s']:.3f} s", f"Steps: {summary['step_count']}"),
                ("Gripper Span", f"{summary['gripper_width_m']*100:.2f} cm", "2-finger Panda"),
            ]
        )
        st.caption(f"End-Effector XYZ (m): `{summary['end_effector_xyz']}`")
        st.caption(f"Arm Joints (rad): `{summary['arm_qpos_rad']}`")
        st.caption(f"Numerical Finite: `{summary['is_finite']}` | Session Lock Busy: `{summary['is_busy']}`")

        with st.expander("Optional External 3D Interactive Viewer Command"):
            st.code(
                '.\\.venv\\Scripts\\python.exe scripts\\run_model_based_robot_demo.py --instruction "Move the red cube next to the blue cube"',
                language="powershell",
            )
            st.caption("Launches MuJoCo's native desktop GLFW 3D window in a standalone process.")

    with col_view:
        render_section_header("MuJoCo Offscreen Render Output")
        if ctx.latest_display_rgb is None or chosen_view != ctx.selected_camera_view:
            ctx.capture_camera_view(chosen_view)
        if ctx.latest_display_rgb is not None:
            st.image(
                ctx.latest_display_rgb,
                caption=(
                    f"{ctx.frame_capture_mode} — {SUPPORTED_CAMERA_VIEWS[ctx.selected_camera_view]['label']} "
                    f"(sim t={ctx.last_captured_sim_time_s:.3f} s)"
                ),
                width="stretch",
            )

        render_section_header("Simulator Physics State Inspector (Read-Only Telemetry)")
        sim_state = ctx.runner.env.get_state()
        cube_rows = [
            {
                "Body": name,
                "Dynamic": cs.is_dynamic,
                "Position XYZ (m)": f"({cs.position[0]:.4f}, {cs.position[1]:.4f}, {cs.position[2]:.4f})",
                "Velocity XYZ (m/s)": f"({cs.linear_velocity[0]:.4f}, {cs.linear_velocity[1]:.4f}, {cs.linear_velocity[2]:.4f})",
            }
            for name, cs in sim_state.cubes.items()
        ]
        cont = sim_state.container
        cube_rows.append(
            {
                "Body": cont.name,
                "Dynamic": cont.is_dynamic,
                "Position XYZ (m)": f"({cont.position[0]:.4f}, {cont.position[1]:.4f}, {cont.position[2]:.4f})",
                "Velocity XYZ (m/s)": "(0.0000, 0.0000, 0.0000)",
            }
        )
        st.dataframe(pd.DataFrame(cube_rows), width="stretch", hide_index=True)
