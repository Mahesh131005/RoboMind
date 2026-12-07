"""RoboMind AI — Stage 8 Local Research Dashboard Entrypoint (Streamlit)."""

from __future__ import annotations

import sys
import uuid
from pathlib import Path

# Ensure project root is on sys.path when invoked via `streamlit run dashboard/app.py`
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import streamlit as st

from dashboard.components import PAGES, render_hero_banner, render_sidebar
from dashboard.pages import (
    execution_history,
    experiments,
    overview,
    robot_simulator,
    task_planning,
    visual_perception,
    world_model,
)
from dashboard.services import (
    ArtifactService,
    DashboardService,
    ExperimentService,
    SessionSimulationRegistry,
)


@st.cache_resource
def get_session_registry() -> SessionSimulationRegistry:
    """Server-side registry mapping session IDs to isolated MuJoCo environments."""
    return SessionSimulationRegistry(root_dir=_PROJECT_ROOT)


@st.cache_resource
def get_shared_services() -> tuple[ArtifactService, ExperimentService, DashboardService]:
    """Initialize stateless artifact, experiment, and overview services."""
    art = ArtifactService(root_dir=_PROJECT_ROOT)
    exp = ExperimentService(root_dir=_PROJECT_ROOT)
    dash = DashboardService(artifact_service=art, root_dir=_PROJECT_ROOT)
    return art, exp, dash


def _inject_theme_css() -> None:
    css_path = _PROJECT_ROOT / "dashboard" / "styles" / "theme.css"
    if css_path.is_file():
        st.markdown(f"<style>{css_path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


def main() -> None:
    st.set_page_config(
        page_title="ROBO MIND AI — Research Dashboard",
        page_icon=":material/precision_manufacturing:",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_theme_css()

    # Keep only a plain string session ID inside st.session_state (no MjData!)
    if "robomind_session_id" not in st.session_state:
        st.session_state["robomind_session_id"] = uuid.uuid4().hex[:12]

    registry = get_session_registry()
    artifact_svc, exp_svc, dashboard_svc = get_shared_services()
    ctx = registry.get_or_create(st.session_state["robomind_session_id"])

    selected_page = render_sidebar(ctx)
    render_hero_banner(
        title="ROBO MIND AI",
        subtitle="Vision-Language-Action Research and Predictive Robotics Platform",
        status_badge="Stages 0–8 Complete",
        mode_badge=f"Mode: {ctx.last_planning_mode}",
    )

    if selected_page == PAGES[0]:
        overview.render_page(dashboard_svc)
    elif selected_page == PAGES[1]:
        robot_simulator.render_page(ctx)
    elif selected_page == PAGES[2]:
        visual_perception.render_page(ctx, artifact_svc)
    elif selected_page == PAGES[3]:
        task_planning.render_page(ctx, artifact_svc)
    elif selected_page == PAGES[4]:
        world_model.render_page(ctx, dashboard_svc, artifact_svc)
    elif selected_page == PAGES[5]:
        experiments.render_page(artifact_svc, exp_svc)
    elif selected_page == PAGES[6]:
        execution_history.render_page(artifact_svc)


if __name__ == "__main__":
    main()
