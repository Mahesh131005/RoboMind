"""Stage 7 paired experimental benchmark comparing Stage 4+5B Baseline vs Stage 7 Model-Based Planner."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from configs import PathConfig
from language import CommandService
from perception import MuJoCoCamera, SceneUnderstanding
from planning import PlanningConfig, RobotPlanningState, create_plan
from planning.model_based_planner import ModelBasedPlanner
from robotics import ManipulationService, PlanExecutor, read_robot_state
from robotics.decision_execution_service import DecisionExecutionService
from simulation import SimulationRunner, load_stage1_config


@dataclass(frozen=True)
class PairedTrialSpec:
    """Definition of one deterministic paired trial run identically under Baseline vs Stage 7."""

    trial_id: str
    category: str
    instruction: str
    cube_overrides: dict[str, tuple[float, float, float]]
    disturbance_mode: str = "none"  # none, pre_pick_shift, pre_place_occupy


def default_paired_trial_suite() -> list[PairedTrialSpec]:
    """10 paired trials covering standard, perturbed, multi-cube, and recovery scenarios."""
    return [
        PairedTrialSpec(
            trial_id="trial_01_next_to",
            category="next_to",
            instruction="Move the red cube next to the blue cube",
            cube_overrides={},
        ),
        PairedTrialSpec(
            trial_id="trial_02_left_right",
            category="left_right",
            instruction="Move the blue cube to the right of the green cube",
            cube_overrides={},
        ),
        PairedTrialSpec(
            trial_id="trial_03_nearest",
            category="nearest_object",
            instruction="Move the nearest object to the left",
            cube_overrides={},
        ),
        PairedTrialSpec(
            trial_id="trial_04_container_single",
            category="container_single",
            instruction="Pick up the yellow cube and place it inside the container",
            cube_overrides={},
        ),
        PairedTrialSpec(
            trial_id="trial_05_stack",
            category="stacking",
            instruction="Place the red cube on top of the blue cube",
            cube_overrides={},
        ),
        PairedTrialSpec(
            trial_id="trial_06_container_all",
            category="container_multi_object",
            instruction="Put all cubes inside the container",
            cube_overrides={},
        ),
        PairedTrialSpec(
            trial_id="trial_07_perturbed_layout_a",
            category="perturbed_positions",
            instruction="Move the blue cube next to the green cube",
            cube_overrides={
                "cube_blue": (0.40, -0.22, 0.025),
                "cube_green": (0.56, -0.05, 0.025),
                "cube_red": (0.42, 0.06, 0.025),
            },
        ),
        PairedTrialSpec(
            trial_id="trial_08_perturbed_layout_b",
            category="perturbed_positions",
            instruction="Move the nearest object to the right",
            cube_overrides={
                "cube_yellow": (0.52, -0.08, 0.025),
                "cube_red": (0.39, -0.20, 0.025),
            },
        ),
        PairedTrialSpec(
            trial_id="trial_09_occupied_slot_recovery",
            category="occupied_slot_recovery",
            instruction="Move the red cube next to the blue cube",
            cube_overrides={},
            disturbance_mode="pre_place_occupy",
        ),
        PairedTrialSpec(
            trial_id="trial_10_displaced_object_recovery",
            category="displaced_object_recovery",
            instruction="Move the red cube to the left",
            cube_overrides={},
            disturbance_mode="pre_pick_shift",
        ),
    ]


def _mean_camera_error(task_results: list[dict[str, Any]]) -> float | None:
    errs = [
        float(tr["result"]["placement_error_m"])
        for tr in task_results
        if tr.get("result", {}).get("placement_error_m") is not None
    ]
    return float(np.mean(errs)) if errs else None


def _count_safety_stops(task_results: list[dict[str, Any]]) -> int:
    return sum(1 for tr in task_results if tr.get("result", {}).get("status") == "SAFETY_STOP")


def run_paired_evaluation(
    trials: list[PairedTrialSpec] | None = None,
    output_report_path: Path | str | None = None,
) -> dict[str, Any]:
    """Execute paired trials comparing Stage 4+5B Baseline vs Stage 7 Model-Based Planner."""
    trial_list = trials or default_paired_trial_suite()
    root = PathConfig().root_dir
    sim_cfg = load_stage1_config(root_dir=root)
    plan_cfg = PlanningConfig.from_json(root / "configs" / "planning_config.json")
    cmd_svc = CommandService(config_path=root / "configs" / "language_config.json")
    scene_model = SceneUnderstanding(config_path=root / "configs" / "perception_config.json")

    # Shared verified Stage 7 planner model loaded once across trials cleanly
    shared_planner = ModelBasedPlanner(stage7_config_path=root / "configs" / "stage7_config.json")

    paired_records: list[dict[str, Any]] = []

    for spec in trial_list:
        # --- Run A: Baseline Stage 4 Geometric Planner + Stage 5B PlanExecutor ---
        r_a = SimulationRunner(config=sim_cfg)
        r_a.reset()
        for cid, pos in spec.cube_overrides.items():
            r_a.env.set_cube_pose(cid, pos)
        r_a.run_headless(num_steps=80)
        cam_a = MuJoCoCamera(r_a.model, r_a.data, camera_name="overview")
        manip_a = ManipulationService(
            r_a.model,
            r_a.data,
            camera=cam_a,
            scene_understanding=scene_model,
            config_path=root / "configs" / "robotics_config.json",
        )
        exec_a = PlanExecutor(manip_a)

        try:
            obs_raw_a = cam_a.capture_observation()
            scene_a = scene_model.detect_scene(obs_raw_a.rgb, obs_raw_a.depth, obs_raw_a.camera_params, obs_raw_a.timestamp)
            ee_a = read_robot_state(r_a.model, r_a.data).end_effector_position
            t_pa0 = time.perf_counter()
            parse_a = cmd_svc.process_instruction(spec.instruction, scene_observation=scene_a)
            plan_a = create_plan(
                parse_a,
                scene_a,
                RobotPlanningState((float(ee_a[0]), float(ee_a[1]), float(ee_a[2])), camera_params=obs_raw_a.camera_params),
                plan_cfg,
            )
            plan_time_a_ms = (time.perf_counter() - t_pa0) * 1000.0

            # Inject identical disturbance before Baseline execute_plan if requested!
            if spec.disturbance_mode == "pre_pick_shift" and plan_a.tasks:
                subj = plan_a.tasks[0].subject_object_id
                cur_p = r_a.env.get_cube_state(subj).position
                r_a.env.set_cube_pose(subj, (float(cur_p[0]) - 0.06, float(cur_p[1]) - 0.05, float(cur_p[2])))
                r_a.run_headless(num_steps=20)
            elif spec.disturbance_mode == "pre_place_occupy" and plan_a.tasks and plan_a.tasks[0].placement_pose:
                tgt_p = plan_a.tasks[0].placement_pose.as_tuple()
                r_a.env.set_cube_pose("cube_green", (tgt_p[0], tgt_p[1], 0.025))
                r_a.run_headless(num_steps=20)

            t_ea0 = time.perf_counter()
            res_a = exec_a.execute_plan(plan_a, initial_observation=scene_a, save_log=False)
            exec_time_a_s = time.perf_counter() - t_ea0

            gt_err_a: float | None = None
            if plan_a.tasks and plan_a.tasks[-1].placement_pose is not None:
                subj_last = plan_a.tasks[-1].subject_object_id
                gt_pos_a = r_a.env.get_cube_state(subj_last).position
                tgt_last = np.array(plan_a.tasks[-1].placement_pose.as_tuple())
                gt_err_a = float(np.linalg.norm(gt_pos_a[:2] - tgt_last[:2]))

            a_summary = {
                "success": bool(res_a.success),
                "status": res_a.status,
                "completed_tasks": res_a.completed_tasks,
                "total_tasks": res_a.total_tasks,
                "camera_placement_error_m": _mean_camera_error(res_a.task_results),
                "gt_final_xy_error_m": round(gt_err_a, 5) if gt_err_a is not None else None,
                "safety_stops": _count_safety_stops(res_a.task_results),
                "planning_time_ms": round(plan_time_a_ms, 2),
                "execution_time_s": round(exec_time_a_s, 3),
            }
        finally:
            manip_a.close()
            cam_a.close()

        # --- Run B: Stage 7 Model-Based Planner + ClosedLoopExecutor + RecoveryManager ---
        r_b = SimulationRunner(config=sim_cfg)
        r_b.reset()
        for cid, pos in spec.cube_overrides.items():
            r_b.env.set_cube_pose(cid, pos)
        r_b.run_headless(num_steps=80)
        cam_b = MuJoCoCamera(r_b.model, r_b.data, camera_name="overview")
        manip_b = ManipulationService(
            r_b.model,
            r_b.data,
            camera=cam_b,
            scene_understanding=scene_model,
            config_path=root / "configs" / "robotics_config.json",
        )
        service_b = DecisionExecutionService(
            manip_b,
            planner=shared_planner,
            stage7_config_path=root / "configs" / "stage7_config.json",
        )

        try:
            obs_raw_b = cam_b.capture_observation()
            scene_b = scene_model.detect_scene(obs_raw_b.rgb, obs_raw_b.depth, obs_raw_b.camera_params, obs_raw_b.timestamp)

            disturbed_once = {"pick": False, "place": False}

            def _pre_pick_hook(task_num: int, task_obj) -> None:
                if spec.disturbance_mode == "pre_pick_shift" and not disturbed_once["pick"]:
                    disturbed_once["pick"] = True
                    cur_p = r_b.env.get_cube_state(task_obj.subject_object_id).position
                    r_b.env.set_cube_pose(
                        task_obj.subject_object_id,
                        (float(cur_p[0]) - 0.06, float(cur_p[1]) - 0.05, float(cur_p[2])),
                    )
                    r_b.run_headless(num_steps=20)

            def _pre_place_hook(task_num: int, task_obj) -> None:
                if (
                    spec.disturbance_mode == "pre_place_occupy"
                    and not disturbed_once["place"]
                    and task_obj.placement_pose is not None
                ):
                    disturbed_once["place"] = True
                    tgt_p = task_obj.placement_pose.as_tuple()
                    r_b.env.set_cube_pose("cube_green", (tgt_p[0], tgt_p[1], 0.025))
                    r_b.run_headless(num_steps=20)

            rep_b = service_b.execute_instruction(
                spec.instruction,
                initial_observation=scene_b,
                pre_pick_hook=_pre_pick_hook if spec.disturbance_mode == "pre_pick_shift" else None,
                pre_place_hook=_pre_place_hook if spec.disturbance_mode == "pre_place_occupy" else None,
                save_log=False,
            )

            ex_b = rep_b.execution_result
            task_res_b = ex_b.task_results if ex_b else []
            resids = [r["max_position_residual_m"] for r in (ex_b.residual_records if ex_b else [])]
            b_summary = {
                "success": bool(rep_b.success),
                "status": rep_b.status,
                "completed_tasks": ex_b.completed_tasks if ex_b else 0,
                "total_tasks": ex_b.total_tasks if ex_b else 0,
                "selected_candidate": (
                    rep_b.planning_result.selected_candidate.candidate.candidate_id
                    if rep_b.planning_result.selected_candidate
                    else None
                ),
                "num_candidates": len(rep_b.planning_result.ranked_candidates),
                "camera_placement_error_m": _mean_camera_error(task_res_b),
                "safety_stops": _count_safety_stops(task_res_b),
                "recovery_attempts": ex_b.recovery_attempts if ex_b else 0,
                "model_fallback_triggered": bool(ex_b.model_fallback_triggered) if ex_b else False,
                "mean_prediction_residual_m": float(np.mean(resids)) if resids else None,
                "planning_time_ms": round(rep_b.planning_result.planning_time_ms, 2),
                "execution_time_s": round(rep_b.total_duration_s, 3),
            }
        finally:
            manip_b.close()
            cam_b.close()

        paired_records.append(
            {
                "trial_id": spec.trial_id,
                "category": spec.category,
                "instruction": spec.instruction,
                "disturbance_mode": spec.disturbance_mode,
                "baseline_stage4_5b": a_summary,
                "model_based_stage7": b_summary,
            }
        )

    n = len(paired_records)
    a_succ = sum(1 for r in paired_records if r["baseline_stage4_5b"]["success"])
    b_succ = sum(1 for r in paired_records if r["model_based_stage7"]["success"])
    a_errs = [r["baseline_stage4_5b"]["camera_placement_error_m"] for r in paired_records if r["baseline_stage4_5b"]["camera_placement_error_m"] is not None]
    b_errs = [r["model_based_stage7"]["camera_placement_error_m"] for r in paired_records if r["model_based_stage7"]["camera_placement_error_m"] is not None]
    a_stops = sum(r["baseline_stage4_5b"]["safety_stops"] for r in paired_records)
    b_stops = sum(r["model_based_stage7"]["safety_stops"] for r in paired_records)
    b_recs = sum(r["model_based_stage7"]["recovery_attempts"] for r in paired_records)
    b_fallbacks = sum(1 for r in paired_records if r["model_based_stage7"]["model_fallback_triggered"])
    b_resids = [r["model_based_stage7"]["mean_prediction_residual_m"] for r in paired_records if r["model_based_stage7"]["mean_prediction_residual_m"] is not None]
    b_rec_trials = [r for r in paired_records if r["model_based_stage7"]["recovery_attempts"] > 0 or r["disturbance_mode"] != "none"]
    b_rec_ok = sum(1 for r in b_rec_trials if r["model_based_stage7"]["success"])

    report = {
        "num_paired_trials": n,
        "summary": {
            "baseline_stage4_5b": {
                "success_count": a_succ,
                "success_rate": round(a_succ / max(1, n), 4),
                "mean_camera_placement_error_m": round(float(np.mean(a_errs)), 5) if a_errs else None,
                "total_safety_stops": a_stops,
                "mean_planning_time_ms": round(float(np.mean([r["baseline_stage4_5b"]["planning_time_ms"] for r in paired_records])), 2),
                "mean_execution_time_s": round(float(np.mean([r["baseline_stage4_5b"]["execution_time_s"] for r in paired_records])), 3),
            },
            "model_based_stage7": {
                "success_count": b_succ,
                "success_rate": round(b_succ / max(1, n), 4),
                "mean_camera_placement_error_m": round(float(np.mean(b_errs)), 5) if b_errs else None,
                "total_safety_stops": b_stops,
                "total_recovery_attempts": b_recs,
                "recovery_success_rate": round(b_rec_ok / max(1, len(b_rec_trials)), 4),
                "model_fallback_frequency": round(b_fallbacks / max(1, n), 4),
                "mean_prediction_residual_m": round(float(np.mean(b_resids)), 5) if b_resids else None,
                "mean_planning_time_ms": round(float(np.mean([r["model_based_stage7"]["planning_time_ms"] for r in paired_records])), 2),
                "mean_execution_time_s": round(float(np.mean([r["model_based_stage7"]["execution_time_s"] for r in paired_records])), 3),
            },
        },
        "trials": paired_records,
    }

    if output_report_path is not None:
        out = Path(output_report_path).resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return report
