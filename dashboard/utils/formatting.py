"""Formatting helpers and statistical utilities for RoboMind AI Stage 8 dashboard."""

from __future__ import annotations

import math
from typing import Any


def format_metric(value: float | int | None, fmt: str = "{:.3f}", suffix: str = "") -> str:
    """Format a numeric KPI or return 'Unavailable' when absent or non-finite."""
    if value is None:
        return "Unavailable"
    if isinstance(value, bool):
        return "Yes" if value else "No"
    try:
        fval = float(value)
    except (TypeError, ValueError):
        return "Unavailable"
    if not math.isfinite(fval):
        return "Unavailable"
    if isinstance(value, int) and fmt == "{:,}":
        return f"{value:,}{suffix}"
    return f"{fmt.format(fval)}{suffix}"


def format_mm(meters: float | None, decimals: int = 3) -> str:
    """Format a length in metres as millimetres."""
    if meters is None or not math.isfinite(float(meters)):
        return "Unavailable"
    return f"{float(meters) * 1000.0:.{decimals}f} mm"


def format_cm(meters: float | None, decimals: int = 2) -> str:
    """Format a length in metres as centimetres."""
    if meters is None or not math.isfinite(float(meters)):
        return "Unavailable"
    return f"{float(meters) * 100.0:.{decimals}f} cm"


def format_pct(ratio: float | None, is_already_pct: bool = False, decimals: int = 1) -> str:
    """Format a fraction [0..1] or percentage as %."""
    if ratio is None or not math.isfinite(float(ratio)):
        return "Unavailable"
    val = float(ratio) if is_already_pct else float(ratio) * 100.0
    return f"{val:.{decimals}f}%"


def wilson_confidence_interval(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float] | None:
    """Compute exact Wilson score confidence interval (default 95%) for binomial proportions."""
    if total <= 0 or successes < 0 or successes > total:
        return None
    n = float(total)
    p = float(successes) / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def safe_get(mapping: dict[str, Any] | None, *keys: str, default: Any = None) -> Any:
    """Safely traverse nested dicts without raising KeyError or TypeError."""
    cur: Any = mapping
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur
