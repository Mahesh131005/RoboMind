"""__init__ for dashboard UI components."""

from dashboard.components.charts import (
    action_distribution_chart,
    baseline_mae_comparison_chart,
    paired_benchmark_chart,
    rollout_horizon_chart,
    training_curves_chart,
    uncertainty_static_vs_moving_chart,
)
from dashboard.components.metric_cards import (
    render_hero_banner,
    render_metric_card,
    render_metric_row,
    render_section_header,
)
from dashboard.components.object_table import (
    detected_objects_dataframe,
    render_candidate_comparison_table,
    render_detected_objects_table,
)
from dashboard.components.sidebar import PAGES, render_sidebar
from dashboard.components.status_indicators import (
    render_architecture_pipeline,
    render_status_pill,
    status_tone,
)

__all__ = [
    "PAGES",
    "action_distribution_chart",
    "baseline_mae_comparison_chart",
    "detected_objects_dataframe",
    "paired_benchmark_chart",
    "render_architecture_pipeline",
    "render_candidate_comparison_table",
    "render_detected_objects_table",
    "render_hero_banner",
    "render_metric_card",
    "render_metric_row",
    "render_section_header",
    "render_sidebar",
    "render_status_pill",
    "rollout_horizon_chart",
    "status_tone",
    "training_curves_chart",
    "uncertainty_static_vs_moving_chart",
]
