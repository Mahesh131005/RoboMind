"""Reusable metric card and header components matching the dark research theme."""

from __future__ import annotations

import html
from typing import Sequence

import streamlit as st


def render_hero_banner(
    title: str = "ROBO MIND AI",
    subtitle: str = "Vision-Language-Action Research and Predictive Robotics Platform",
    status_badge: str = "Stages 0–8 Complete",
    mode_badge: str = "Local Simulation (127.0.0.1)",
) -> None:
    """Render the consistent top hero banner with status and execution mode pills."""
    st.markdown(
        f"""
        <div class="rm-hero">
            <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.6rem;">
                <div>
                    <div class="rm-hero-title">{html.escape(title)}</div>
                    <div class="rm-hero-subtitle">{html.escape(subtitle)}</div>
                </div>
                <div style="display:flex;gap:0.45rem;align-items:center;flex-wrap:wrap;">
                    <span class="rm-pill rm-pill-ok">{html.escape(status_badge)}</span>
                    <span class="rm-pill rm-pill-purple">{html.escape(mode_badge)}</span>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_header(text: str) -> None:
    """Render a consistent section subheader."""
    st.markdown(f'<div class="rm-section-header">{html.escape(text)}</div>', unsafe_allow_html=True)


def render_metric_card(
    label: str,
    value: str,
    delta: str | None = None,
) -> None:
    """Render one styled dark-theme KPI card."""
    delta_html = f'<div class="rm-metric-delta">{html.escape(delta)}</div>' if delta else ""
    st.markdown(
        f"""
        <div class="rm-card">
            <div class="rm-metric-label">{html.escape(label)}</div>
            <div class="rm-metric-value">{html.escape(str(value))}</div>
            {delta_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_metric_row(items: Sequence[tuple[str, str, str | None]]) -> None:
    """Render a responsive horizontal row of KPI cards."""
    if not items:
        return
    cols = st.columns(len(items))
    for col, (lbl, val, delta) in zip(cols, items):
        with col:
            render_metric_card(lbl, val, delta)
