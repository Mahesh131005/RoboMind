"""Sidebar navigation and active session status sidebar component."""

from __future__ import annotations

import streamlit as st

from dashboard.services.simulation_service import SessionSimulationContext

PAGES: list[str] = [
    "1. Overview",
    "2. Robot Simulator",
    "3. Visual Perception",
    "4. Task Planning & Control",
    "5. World Model Research",
    "6. Experiments & Benchmarks",
    "7. Execution History",
]


def render_sidebar(ctx: SessionSimulationContext) -> str:
    """Render sidebar page selector, active session state, and quick sim controls."""
    with st.sidebar:
        st.markdown("### ROBO MIND AI")
        st.caption("Local Research Control Panel (`127.0.0.1`)")
        selected = st.radio("Navigation", PAGES, label_visibility="collapsed")

        st.markdown("---")
        summary = ctx.get_robot_and_sim_summary()
        st.markdown("**Session Status**")
        st.caption(f"Session ID: `{summary['session_id']}`")
        st.caption(f"Sim Time: `{summary['simulation_time_s']:.3f} s` | Steps: `{summary['step_count']}`")
        st.caption(f"Mode: `{ctx.last_planning_mode}`")
        st.caption("Busy: `YES`" if summary["is_busy"] else "Busy: `IDLE`")

        if st.button("Reset Session Simulation", width="stretch"):
            ctx.reset_simulation()
            st.toast("Session simulation reset to home keyframe.")

        st.markdown("---")
        st.caption("Hardware: None (MuJoCo 4.1.0 + Franka Panda)")
        st.caption("Network: Localhost only | Offline checkpoints")
    return selected
