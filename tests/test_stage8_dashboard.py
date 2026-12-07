"""Stage 8 comprehensive automated acceptance tests for the RoboMind AI Research Dashboard."""

from __future__ import annotations

import csv
import io
import json
import shutil
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent


# --- 1. Imports, UI Dependencies & Theme ---


def test_dashboard_packages_and_pages_importable() -> None:
    import dashboard
    import dashboard.app as app_mod
    from dashboard.components import PAGES
    from dashboard.pages import (
        execution_history,
        experiments,
        overview,
        robot_simulator,
        task_planning,
        visual_perception,
        world_model,
    )

    assert len(PAGES) == 7
    assert hasattr(app_mod, "main")
    for pg in (overview, robot_simulator, visual_perception, task_planning, world_model, experiments, execution_history):
        assert hasattr(pg, "render_page")
    assert hasattr(dashboard, "SessionSimulationRegistry")


def test_ui_dependencies_and_requirements_file_present() -> None:
    from scripts.run_dashboard import check_ui_dependencies

    req_ui = PROJECT_ROOT / "requirements-ui.txt"
    assert req_ui.is_file()
    text = req_ui.read_text(encoding="utf-8").lower()
    for pkg in ("streamlit", "plotly", "matplotlib", "pandas", "pillow"):
        assert pkg in text

    ok, missing = check_ui_dependencies()
    assert ok is True, f"Missing UI dependencies: {missing}"


def test_theme_css_and_launcher_scripts_present() -> None:
    css = PROJECT_ROOT / "dashboard" / "styles" / "theme.css"
    ps1 = PROJECT_ROOT / "scripts" / "run_dashboard.ps1"
    py = PROJECT_ROOT / "scripts" / "run_dashboard.py"
    assert css.is_file() and "#0d1117" in css.read_text(encoding="utf-8")
    assert ps1.is_file() and "run_dashboard.py" in ps1.read_text(encoding="utf-8")
    assert py.is_file() and "127.0.0.1" in py.read_text(encoding="utf-8")


# --- 2. Formatting, Validation & Statistical Helpers ---


def test_formatting_and_wilson_confidence_interval() -> None:
    from dashboard.utils import format_cm, format_metric, format_mm, format_pct, wilson_confidence_interval

    assert format_metric(None) == "Unavailable"
    assert format_metric(float("nan")) == "Unavailable"
    assert format_mm(0.000262) == "0.262 mm"
    assert format_cm(0.0101) == "1.01 cm"
    assert format_pct(0.9) == "90.0%"

    ci = wilson_confidence_interval(9, 10)
    assert ci is not None
    lo, hi = ci
    assert 0.55 < lo < 0.90 < hi < 1.0


def test_validation_rejects_empty_and_out_of_bounds_inputs() -> None:
    from dashboard.utils import validate_experiment_params, validate_instruction_text

    assert validate_instruction_text("")[0] is False
    assert validate_instruction_text("12345")[0] is False
    assert validate_instruction_text("Move the red cube next to the blue cube") == (True, None)

    assert validate_experiment_params(0, 100)[0] is False
    assert validate_experiment_params(25, 100)[0] is False
    assert validate_experiment_params(3, -1)[0] is False
    assert validate_experiment_params(3, 100) == (True, None)


# --- 3. Artifact Reading, Missing Artifacts & Failed Executions ---


def test_artifact_service_loads_real_stage6_and_stage7_metrics() -> None:
    from dashboard.services import ArtifactService

    art = ArtifactService(root_dir=PROJECT_ROOT)
    s6 = art.load_stage6_artifacts()
    assert s6["dataset_metadata"]["total_transitions"] == 13534
    assert s6["evaluation_report"]["world_model"]["position_mae_m"] > 0.0
    assert len(s6["training_metrics"]["members"]) == 3

    s7 = art.load_stage7_paired_report()
    assert s7 is not None
    assert s7["num_paired_trials"] == 10


def test_artifact_service_handles_missing_artifacts_gracefully(tmp_path: Path) -> None:
    from dashboard.services import ArtifactService, DashboardService

    # Create bare empty project dir without artifacts
    (tmp_path / "configs").mkdir()
    art = ArtifactService(root_dir=tmp_path)
    dash = DashboardService(artifact_service=art, root_dir=tmp_path)

    s6 = art.load_stage6_artifacts()
    assert all(v is None for v in s6.values())
    assert art.load_stage7_paired_report() is None
    assert art.load_execution_history() == []

    ov = dash.get_system_overview(collect_tests=False)
    assert ov["model_performance"]["position_mae_m"] is None
    assert ov["system_metrics"]["ensemble_members"] is None


def test_execution_history_preserves_failed_and_partial_records(tmp_path: Path) -> None:
    from dashboard.services import ArtifactService

    s5_dir = tmp_path / "artifacts" / "stage5b"
    s7_dir = tmp_path / "artifacts" / "stage7"
    s5_dir.mkdir(parents=True)
    s7_dir.mkdir(parents=True)

    # Write a FAILED Stage 5B execution and a SAFETY_STOP Stage 7 record
    (s5_dir / "exec_fail01.json").write_text(
        json.dumps(
            {
                "execution_id": "exec_fail01",
                "success": False,
                "status": "PARTIAL",
                "original_instruction": "Put all cubes inside the container",
                "completed_tasks": 1,
                "total_tasks": 4,
                "completed_actions": ["step_001"],
                "task_results": [{"task_id": "task_02", "result": {"object_id": "cube_blue", "status": "SAFETY_STOP"}}],
            }
        ),
        encoding="utf-8",
    )
    (s7_dir / "dec_stop02.json").write_text(
        json.dumps(
            {
                "decision_id": "dec_stop02",
                "success": False,
                "status": "SAFETY_STOP",
                "instruction": "Move the red cube next to the blue cube",
                "total_duration_s": 0.91,
                "planning_result": {"selected_candidate_id": "cand_01_right"},
                "execution_result": {
                    "completed_tasks": 0,
                    "total_tasks": 1,
                    "recovery_attempts": 1,
                    "completed_actions": [],
                    "task_results": [{"task_id": "task_01", "result": {"object_id": "cube_red", "status": "SAFETY_STOP"}}],
                    "residual_records": [],
                },
            }
        ),
        encoding="utf-8",
    )

    records = ArtifactService(root_dir=tmp_path).load_execution_history()
    by_id = {r.record_id: r for r in records}
    assert "exec_fail01" in by_id and by_id["exec_fail01"].status == "PARTIAL"
    assert by_id["exec_fail01"].safety_stops == 1
    assert "dec_stop02" in by_id and by_id["dec_stop02"].status == "SAFETY_STOP"
    assert by_id["dec_stop02"].recovery_attempts == 1


# --- 4. JSON & CSV Exports ---


def test_json_and_csv_exports_from_real_paired_report() -> None:
    from dashboard.services import ArtifactService

    art = ArtifactService(root_dir=PROJECT_ROOT)
    rep = art.load_stage7_paired_report()
    assert rep is not None

    sum_csv = art.benchmark_summary_to_csv_bytes(rep).decode("utf-8")
    trial_csv = art.benchmark_trials_to_csv_bytes(rep).decode("utf-8")

    sum_rows = list(csv.reader(io.StringIO(sum_csv)))
    trial_rows = list(csv.reader(io.StringIO(trial_csv)))
    assert sum_rows[0] == ["method", "metric", "value"]
    assert len(sum_rows) > 8
    assert trial_rows[0][0] == "trial_id"
    assert len(trial_rows) == 11  # header + 10 paired trials


# --- 5. Session Isolation & Simulation Lifecycle ---


def test_session_isolation_prevents_shared_mjdata_corruption() -> None:
    from dashboard.services import SessionSimulationRegistry

    reg = SessionSimulationRegistry(root_dir=PROJECT_ROOT)
    try:
        ctx_a = reg.get_or_create("sess_alpha")
        ctx_b = reg.get_or_create("sess_beta")

        assert ctx_a is not ctx_b
        assert ctx_a.runner is not ctx_b.runner
        assert ctx_a.runner.data is not ctx_b.runner.data

        # Mutate cube pose in session A only; session B must stay unperturbed
        orig_b = ctx_b.runner.env.get_cube_state("cube_red").position.copy()
        ctx_a.runner.env.set_cube_pose("cube_red", (0.72, 0.15, 0.025))
        after_b = ctx_b.runner.env.get_cube_state("cube_red").position.copy()

        assert abs(ctx_a.runner.env.get_cube_state("cube_red").position[0] - 0.72) < 1e-6
        assert float(abs(orig_b[0] - after_b[0])) < 1e-6
    finally:
        reg.close_all()


def test_simulation_lifecycle_camera_views_safe_home_and_reset() -> None:
    from dashboard.services import SessionSimulationRegistry

    reg = SessionSimulationRegistry(root_dir=PROJECT_ROOT)
    try:
        ctx = reg.get_or_create("sess_lifecycle")
        rgb_ov = ctx.capture_camera_view("overview")
        rgb_top = ctx.capture_camera_view("top_down")
        assert rgb_ov.shape == (480, 640, 3)
        assert rgb_top.shape == (480, 640, 3)

        home_res = ctx.move_to_safe_home()
        assert home_res["success"] is True

        ctx.runner.env.set_cube_pose("cube_red", (0.70, -0.30, 0.025))
        st = ctx.reset_simulation()
        assert st.is_finite is True
        # Home reset restores red cube back near nominal ~0.44m
        assert abs(float(st.cubes["cube_red"].position[0]) - 0.44) < 0.02
    finally:
        reg.close_all()


# --- 6. Visual Perception & World Model Page Integration ---


def test_visual_perception_refresh_returns_camera_only_detections() -> None:
    from dashboard.components import detected_objects_dataframe
    from dashboard.services import SessionSimulationRegistry

    reg = SessionSimulationRegistry(root_dir=PROJECT_ROOT)
    try:
        ctx = reg.get_or_create("sess_perc")
        obs = ctx.refresh_perception(save_artifacts=False)
        assert len(obs.objects) == 5
        assert ctx.latest_depth_rgb is not None
        assert ctx.latest_annotated_rgb is not None

        df = detected_objects_dataframe(obs)
        assert len(df) == 5
        assert "Object ID" in df.columns
        assert "Score" in df.columns
        # Verify simulator ground-truth columns are NOT exposed in perception table
        assert "ground_truth" not in " ".join(df.columns).lower()
    finally:
        reg.close_all()


def test_world_model_controlled_prediction_demo_runs_without_training() -> None:
    from dashboard.services import DashboardService, SessionSimulationRegistry

    reg = SessionSimulationRegistry(root_dir=PROJECT_ROOT)
    dash = DashboardService(root_dir=PROJECT_ROOT)
    try:
        ctx = reg.get_or_create("sess_wm_demo")
        out = dash.run_controlled_world_model_prediction(ctx, "cube_red", "LIFT_PROBE", horizon_steps=5)
        assert out["observation_source"] == "runtime_camera"
        assert len(out["trajectory"]) == 5
        assert out["trajectory"][-1]["horizon_s"] == 0.5
        assert out["trajectory"][0]["position_std_m"] is not None
    finally:
        reg.close_all()


def test_dashboard_overview_loads_real_system_and_benchmark_metrics() -> None:
    from dashboard.services import DashboardService

    dash = DashboardService(root_dir=PROJECT_ROOT)
    ov = dash.get_system_overview(collect_tests=False)
    assert ov["system_metrics"]["completed_stages"] >= 8
    assert ov["system_metrics"]["ensemble_members"] == 3
    assert ov["system_metrics"]["physics_transitions"] == 13534
    assert ov["robotics_performance"]["stage7_paired_trials"] == 10
    assert ov["robotics_performance"]["stage7_model_based_success_rate"] == 1.0


# --- 7. Planning Preview & Invalid Command Handling ---


def test_planning_preview_supports_baseline_and_model_based_without_moving_robot() -> None:
    from dashboard.services import SessionSimulationRegistry
    from language.schemas import ParseStatus
    from planning.schemas import PlanningStatus

    reg = SessionSimulationRegistry(root_dir=PROJECT_ROOT)
    try:
        ctx = reg.get_or_create("sess_preview")
        before_qpos = ctx.runner.env.get_arm_qpos().copy()

        p_base = ctx.preview_instruction("Move the red cube next to the blue cube", mode="Geometric Baseline (Stage 4+5B)")
        assert p_base.parse_result.status == ParseStatus.SUCCESS
        assert p_base.baseline_plan is not None and p_base.baseline_plan.status == PlanningStatus.SUCCESS

        p_mb = ctx.preview_instruction("Move the red cube next to the blue cube", mode="Model-Based (Stage 7)")
        assert p_mb.model_based_result is not None
        assert p_mb.model_based_result.status == PlanningStatus.SUCCESS
        assert len(p_mb.model_based_result.ranked_candidates) == 4
        assert p_mb.model_based_result.selected_candidate is not None

        # Preview MUST NOT move robot joints
        after_qpos = ctx.runner.env.get_arm_qpos().copy()
        assert float(max(abs(before_qpos - after_qpos))) < 1e-6
    finally:
        reg.close_all()


def test_planning_preview_handles_invalid_commands_cleanly() -> None:
    from dashboard.services import SessionSimulationRegistry
    from language.schemas import ParseStatus

    reg = SessionSimulationRegistry(root_dir=PROJECT_ROOT)
    try:
        ctx = reg.get_or_create("sess_bad_cmd")
        prev = ctx.preview_instruction("Dance around the room", mode="Model-Based (Stage 7)")
        assert prev.parse_result.status != ParseStatus.SUCCESS
        assert prev.model_based_result is not None
        assert prev.model_based_result.selected_plan is None
    finally:
        reg.close_all()


# --- 8. Charts & Experiment Runner ---


def test_plotly_charts_generate_without_errors() -> None:
    from dashboard.components import (
        action_distribution_chart,
        baseline_mae_comparison_chart,
        paired_benchmark_chart,
        rollout_horizon_chart,
        training_curves_chart,
        uncertainty_static_vs_moving_chart,
    )
    from dashboard.services import ArtifactService

    art = ArtifactService(root_dir=PROJECT_ROOT)
    s6 = art.load_stage6_artifacts()
    s7 = art.load_stage7_paired_report()
    assert s7 is not None

    for fig in (
        training_curves_chart(s6["training_metrics"]),
        baseline_mae_comparison_chart(s6["evaluation_report"]),
        rollout_horizon_chart(s6["evaluation_report"]),
        uncertainty_static_vs_moving_chart(s6["evaluation_report"]),
        action_distribution_chart(s6["dataset_metadata"]),
        paired_benchmark_chart(s7),
    ):
        assert len(fig.data) >= 1


def test_seeded_experiment_specs_are_identical_and_runner_does_not_overwrite(tmp_path: Path) -> None:
    from dashboard.services import ExperimentService, build_seeded_trial_specs

    specs1 = build_seeded_trial_specs("next_to", num_trials=2, seed_start=77)
    specs2 = build_seeded_trial_specs("next_to", num_trials=2, seed_start=77)
    assert specs1 == specs2
    assert len(specs1) == 2

    # Mirror minimal configs + stage6 checkpoints into tmp root via symlink/copy? No — test directly with tmp output check!
    # Run quick 1-trial Stage 7 experiment inside PROJECT_ROOT stage8/experiments then clean up test file!
    exp_svc = ExperimentService(root_dir=PROJECT_ROOT)
    s7_before = (PROJECT_ROOT / "artifacts" / "stage7" / "paired_evaluation_report.json").read_text(encoding="utf-8")
    report = exp_svc.run_custom_experiment(
        task_category="next_to",
        num_trials=1,
        method_mode="model_based_stage7",
        seed_start=999,
    )
    try:
        assert report["summary"]["model_based_stage7"]["success_count"] == 1
        assert Path(report["_file_path"]).is_file()
        assert Path(report["_csv_path"]).is_file()
        # Verify canonical Stage 7 report was NOT overwritten!
        s7_after = (PROJECT_ROOT / "artifacts" / "stage7" / "paired_evaluation_report.json").read_text(encoding="utf-8")
        assert s7_before == s7_after
    finally:
        Path(report["_file_path"]).unlink(missing_ok=True)
        Path(report["_csv_path"]).unlink(missing_ok=True)


# --- 9. End-to-End Manipulation & Streamlit AppTest Smoke ---


def test_dashboard_end_to_end_move_red_next_to_blue_in_mujoco() -> None:
    from dashboard.services import ArtifactService, SessionSimulationRegistry

    reg = SessionSimulationRegistry(root_dir=PROJECT_ROOT)
    created_log: Path | None = None
    try:
        ctx = reg.get_or_create("sess_e2e_manip")
        rep = ctx.execute_instruction(
            "Move the red cube next to the blue cube",
            mode="Model-Based (Stage 7)",
            save_log=True,
        )
        assert rep["success"] is True
        assert rep["status"] == "SUCCESS"
        assert rep["completed_tasks"] == 1
        if rep.get("log_path"):
            created_log = Path(rep["log_path"])
            assert created_log.is_file()
            json_bytes = ArtifactService.to_json_bytes(rep["payload"])
            parsed = json.loads(json_bytes.decode("utf-8"))
            assert parsed["decision_id"] == rep["record_id"]
    finally:
        reg.close_all()
        if created_log is not None:
            created_log.unlink(missing_ok=True)


def test_streamlit_apptest_loads_overview_and_pages_cleanly() -> None:
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(PROJECT_ROOT / "dashboard" / "app.py"), default_timeout=45)
    at.run()
    assert not at.exception
    assert len(at.radio) >= 1

    # Switch cleanly to Page 6 (Experiments) and Page 7 (Execution History) via sidebar navigation
    at.sidebar.radio[0].set_value("6. Experiments & Benchmarks").run()
    assert not at.exception
    at.sidebar.radio[0].set_value("7. Execution History").run()
    assert not at.exception
    at.sidebar.radio[0].set_value("5. World Model Research").run()
    assert not at.exception
    at.sidebar.radio[0].set_value("3. Visual Perception").run()
    assert not at.exception
    at.sidebar.radio[0].set_value("4. Task Planning & Control").run()
    assert not at.exception
    preview_btns = [b for b in at.button if b.label == "PREVIEW PLAN"]
    assert len(preview_btns) == 1
    preview_btns[0].click().run()
    assert not at.exception
    at.sidebar.radio[0].set_value("2. Robot Simulator").run()
    assert not at.exception
