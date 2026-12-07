"""Status indicator pills and architecture pipeline diagram component."""

from __future__ import annotations

import html
from typing import Sequence

import streamlit as st


def status_tone(status_text: str | None) -> str:
    """Map robotics/planning status strings to CSS pill variants."""
    s = (status_text or "").upper()
    if any(k in s for k in ("SUCCESS", "OK", "FEASIBLE", "COMPLETED", "PASS", "READY")):
        return "ok"
    if any(k in s for k in ("WARN", "PARTIAL", "INCONCLUSIVE", "FALLBACK", "BUSY", "SNAPSHOT")):
        return "warn"
    if any(k in s for k in ("FAIL", "ERROR", "SAFETY_STOP", "INFEASIBLE", "INVALID", "REJECT")):
        return "err"
    return "info"


def render_status_pill(label: str, tone: str | None = None) -> None:
    """Render an inline colored badge."""
    resolved = tone or status_tone(label)
    st.markdown(
        f'<span class="rm-pill rm-pill-{html.escape(resolved)}">{html.escape(label)}</span>',
        unsafe_allow_html=True,
    )


def render_architecture_pipeline(
    stages: Sequence[tuple[str, str]] | None = None,
) -> None:
    """Render the end-to-end Vision -> Language -> Planning -> World Model -> Control -> Verification flow."""
    nodes = stages or [
        ("Vision (Stage 2)", "RGB-D + HSV + 3D Depth"),
        ("Language (Stage 3)", "NLU + Entity Grounding"),
        ("Planning (Stage 4/7)", "Multi-Candidate + Risk"),
        ("World Model (Stage 6)", "3-Ensemble <=0.50s Rollout"),
        ("Robot Control (Stage 5A/B)", "DLS IK + SafetyMonitor"),
        ("Verification (Stage 5B/7)", "Camera Check + Recovery"),
    ]
    parts: list[str] = ['<div class="rm-pipeline-box">']
    for idx, (title, sub) in enumerate(nodes):
        if idx > 0:
            parts.append('<span class="rm-pipeline-arrow">&rarr;</span>')
        parts.append(
            f'<div class="rm-pipeline-node">'
            f'<div>{html.escape(title)}</div>'
            f'<div style="font-size:0.72rem;color:#94a3b8;font-weight:400;">{html.escape(sub)}</div>'
            f"</div>"
        )
    parts.append("</div>")
    st.markdown("".join(parts), unsafe_allow_html=True)
