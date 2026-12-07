"""Experiment execution and non-destructive paired benchmark reporting service."""

from __future__ import annotations

import csv
import io
import json
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from configs import PathConfig
from language import CommandService
from perception import MuJoCoCamera, SceneUnderstanding
from planning import PlanningConfig, RobotPlanningState, create_plan
from planning.model_based_planner import ModelBasedPlanner
from robotics import ManipulationService, PlanExecutor, read_robot_state
from robotics.decision_execution_service import DecisionExecutionService
from simulation import SimulationRunner, load_stage1_config
from world_model.stage7_evaluation import PairedTrialSpec, default_paired_trial_suite

_CATEGORY_TO_SPEC: dict[str, tuple[str, str]] = {
    "next_to": ("Move the red cube next to the blue cube", "none"),
    "left_right": ("Move the blue cube to the right of the green cube", "none"),
    "nearest_object": ("Move the nearest object to the left", "none"),
    "container_single": ("Pick up the yellow cube and place it inside the container", "none"),
    "stacking": ("Place the red cube on top of the blue cube", "none"),
    "container_multi_object": ("Put all cubes inside the container", "none"),
    "occupied_slot_recovery": ("Move the red cube next to the blue cube", "pre_place_occupy"),
    "displaced_object_recovery": ("Move the red cube to the left", "pre_pick_shift"),
}


def build_seeded_trial_specs(
    task_category: str,
    num_trials: int,
    seed_start: int,
) -> list[PairedTrialSpec]:
    """Generate deterministic paired trial specs with identical cube overrides per seed."""
    if task_category == "mixed_paired_suite":
        base = default_paired_trial_suite()
        return base[: max(1, min(num_trials, len(base)))]

    instr, dist_mode = _CATEGORY_TO_SPEC.get(
        task_category,
        ("Move the red cube next to the blue cube", "none"),
    )
    specs: list[PairedTrialSpec] = []
    for i in range(num_trials):
        seed = seed_start + i
        rng = np.random.default_rng(seed)
        if i == 0:
            overrides: dict[str, tuple[float, float, float]] = {}
        else:
            # Bounded safe perturbations avoiding inter-cube overlap on table
            dx_r, dy_r = rng.uniform(-0.025, 0.025, size=2)
            dx_b, dy_b = rng.uniform(-0.02, 0.02, size=2)
            overrides = {
                "cube_red": (round(0.44 + float(dx_r), 4), round(-0.20 + float(dy_r), 4), 0.025),
                "cube_blue": (round(0.56 + float(dx_b), 4), round(-0.14 + float(dy_b), 4), 0.025),
            }
        specs.append(
            PairedTrialSpec(
                trial_id=f"exp_{task_category}_seed_{seed}",
                category=task_category,
                instruction=instr,
                cube_overrides=overrides,
                disturbance_mode=dist_mode,
            )
        )
    return specs


def _mean_cam_err(task_results: list[dict[str, Any]]) -> float | None:
    vals = [
        float(tr["result"]["placement_error_m"])
        for tr in task_results
        if isinstance(tr, dict) and tr.get("result", {}).get("placement_error_m") is not None
    ]
    return float(np.mean(vals)) if vals else None


def _run_single_trial_for_method(
    spec: PairedTrialSpec,
    method: str,
    root: Path,
    sim_cfg: Any,
    plan_cfg: PlanningConfig,
    cmd_svc: CommandService,
    scene_model: SceneUnderstanding,
    shared_planner: ModelBasedPlanner | None,
) -> dict[str, Any]:
    runner = SimulationRunner(config=sim_cfg)
    runner.reset()
    for cid, pos in spec.cube_overrides.items():
        runner.env.set_cube_pose(cid, pos)
    runner.run_headless(num_steps=80)

    cam = MuJoCoCamera(runner.model, runner.data, camera_name="overview")
    manip = ManipulationService(
        runner.model,
        runner.data,
        camera=cam,
        scene_understanding=scene_model,
        config_path=root / "configs" / "robotics_config.json",
    )
    try:
        obs_raw = cam.capture_observation()
        scene = scene_model.detect_scene(obs_raw.rgb, obs_raw.depth, obs_raw.camera_params, obs_raw.timestamp)
        ee = read_robot_state(runner.model, runner.data).end_effector_position

        if method == "baseline":
            t0 = time.perf_counter()
            pr = cmd_svc.process_instruction(spec.instruction, scene_observation=scene)
            plan = create_plan(
                pr,
                scene,
                RobotPlanningState((float(ee[0]), float(ee[1]), float(ee[2])), camera_params=obs_raw.camera_params),
                plan_cfg,
            )
            plan_ms = (time.perf_counter() - t0) * 1000.0
            if spec.disturbance_mode == "pre_pick_shift" and plan.tasks:
                subj = plan.tasks[0].subject_object_id
                cur = runner.env.get_cube_state(subj).position
                runner.env.set_cube_pose(subj, (float(cur[0]) - 0.06, float(cur[1]) - 0.05, float(cur[2])))
                runner.run_headless(num_steps=20)
            elif spec.disturbance_mode == "pre_place_occupy" and plan.tasks and plan.tasks[0].placement_pose:
                tgt = plan.tasks[0].placement_pose.as_tuple()
                runner.env.set_cube_pose("cube_green", (tgt[0], tgt[1], 0.025))
                runner.run_headless(num_steps=20)
            te0 = time.perf_counter()
            res = PlanExecutor(manip).execute_plan(plan, initial_observation=scene, save_log=False)
            exec_s = time.perf_counter() - te0
            stops = sum(1 for tr in res.task_results if tr.get("result", {}).get("status") == "SAFETY_STOP")
            return {
                "success": bool(res.success),
                "status": res.status,
                "completed_tasks": res.completed_tasks,
                "total_tasks": res.total_tasks,
                "camera_placement_error_m": _mean_cam_err(res.task_results),
                "safety_stops": stops,
                "planning_time_ms": round(plan_ms, 2),
                "execution_time_s": round(exec_s, 3),
            }

        assert shared_planner is not None
        svc = DecisionExecutionService(
            manipulation_service=manip,
            planner=shared_planner,
            stage7_config_path=root / "configs" / "stage7_config.json",
        )
        done_flag = {"done": False}

        def pre_pick_hook(idx: int, task: Any) -> None:
            if spec.disturbance_mode == "pre_pick_shift" and not done_flag["done"]:
                done_flag["done"] = True
                cur = runner.env.get_cube_state(task.subject_object_id).position
                runner.env.set_cube_pose(task.subject_object_id, (float(cur[0]) - 0.06, float(cur[1]) - 0.05, float(cur[2])))
                runner.run_headless(num_steps=20)

        def pre_place_hook(idx: int, task: Any) -> None:
            if spec.disturbance_mode == "pre_place_occupy" and not done_flag["done"] and task.placement_pose:
                done_flag["done"] = True
                tgt = task.placement_pose.as_tuple()
                runner.env.set_cube_pose("cube_green", (tgt[0], tgt[1], 0.025))
                runner.run_headless(num_steps=20)

        te0 = time.perf_counter()
        rep = svc.execute_instruction(
            spec.instruction,
            initial_observation=scene,
            pre_pick_hook=pre_pick_hook,
            pre_place_hook=pre_place_hook,
            save_log=False,
        )
        exec_s = time.perf_counter() - te0
        er = rep.execution_result
        tresults = er.task_results if er else []
        stops = sum(1 for tr in tresults if tr.get("result", {}).get("status") == "SAFETY_STOP")
        res_recs = [
            r.get("subject_position_residual_m")
            for r in (er.residual_records if er else [])
            if r.get("subject_position_residual_m") is not None
        ]
        return {
            "success": bool(rep.success),
            "status": rep.status,
            "completed_tasks": er.completed_tasks if er else 0,
            "total_tasks": er.total_tasks if er else 0,
            "selected_candidate": (
                rep.planning_result.selected_candidate.candidate.candidate_id
                if rep.planning_result.selected_candidate
                else None
            ),
            "camera_placement_error_m": _mean_cam_err(tresults),
            "safety_stops": stops,
            "recovery_attempts": er.recovery_attempts if er else 0,
            "model_fallback_triggered": any(
                r.get("fallback_to_geometric") for r in (er.residual_records if er else [])
            ),
            "mean_prediction_residual_m": round(float(np.mean(res_recs)), 5) if res_recs else None,
            "planning_time_ms": round(rep.planning_result.planning_time_ms, 2),
            "execution_time_s": round(exec_s, 3),
        }
    finally:
        manip.close()
        cam.close()


class ExperimentService:
    """Runs bounded configurable single-method or paired MuJoCo experiments."""

    def __init__(self, root_dir: Path | str | None = None) -> None:
        self.paths = PathConfig(root_dir=Path(root_dir) if root_dir is not None else PathConfig().root_dir)

    def run_custom_experiment(
        self,
        task_category: str,
        num_trials: int,
        method_mode: str,  # paired, baseline_stage4_5b, model_based_stage7
        seed_start: int = 100,
    ) -> dict[str, Any]:
        """Run and persist a non-overwriting custom experiment report (JSON + CSV)."""
        root = self.paths.root_dir
        sim_cfg = load_stage1_config(root_dir=root)
        plan_cfg = PlanningConfig.from_json(root / "configs" / "planning_config.json")
        cmd_svc = CommandService(config_path=root / "configs" / "language_config.json")
        scene_model = SceneUnderstanding(config_path=root / "configs" / "perception_config.json")

        specs = build_seeded_trial_specs(task_category, num_trials, seed_start)
        shared_planner = (
            ModelBasedPlanner(stage7_config_path=root / "configs" / "stage7_config.json")
            if method_mode in ("paired", "model_based_stage7")
            else None
        )

        trial_rows: list[dict[str, Any]] = []
        for spec in specs:
            row: dict[str, Any] = {
                "trial_id": spec.trial_id,
                "category": spec.category,
                "instruction": spec.instruction,
                "disturbance_mode": spec.disturbance_mode,
                "baseline_stage4_5b": None,
                "model_based_stage7": None,
            }
            if method_mode in ("paired", "baseline_stage4_5b"):
                row["baseline_stage4_5b"] = _run_single_trial_for_method(
                    spec, "baseline", root, sim_cfg, plan_cfg, cmd_svc, scene_model, None
                )
            if method_mode in ("paired", "model_based_stage7"):
                row["model_based_stage7"] = _run_single_trial_for_method(
                    spec, "stage7", root, sim_cfg, plan_cfg, cmd_svc, scene_model, shared_planner
                )
            trial_rows.append(row)

        def _summarize(key: str) -> dict[str, Any] | None:
            items = [r[key] for r in trial_rows if isinstance(r.get(key), dict)]
            if not items:
                return None
            succ = sum(1 for x in items if x["success"])
            errs = [x["camera_placement_error_m"] for x in items if x["camera_placement_error_m"] is not None]
            ptimes = [x["planning_time_ms"] for x in items]
            etimes = [x["execution_time_s"] for x in items]
            out: dict[str, Any] = {
                "trials": len(items),
                "success_count": succ,
                "success_rate": round(succ / len(items), 4),
                "mean_camera_placement_error_m": round(float(np.mean(errs)), 5) if errs else None,
                "total_safety_stops": sum(x["safety_stops"] for x in items),
                "mean_planning_time_ms": round(float(np.mean(ptimes)), 2),
                "mean_execution_time_s": round(float(np.mean(etimes)), 3),
            }
            if key == "model_based_stage7":
                rec_cnt = sum(x.get("recovery_attempts", 0) for x in items)
                res_vals = [
                    x["mean_prediction_residual_m"]
                    for x in items
                    if x.get("mean_prediction_residual_m") is not None
                ]
                out["total_recovery_attempts"] = rec_cnt
                out["mean_prediction_residual_m"] = (
                    round(float(np.mean(res_vals)), 5) if res_vals else None
                )
            return out

        exp_id = f"exp_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        report = {
            "experiment_id": exp_id,
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "task_category": task_category,
            "method_mode": method_mode,
            "seed_start": seed_start,
            "num_paired_trials": len(trial_rows),
            "summary": {
                k: v
                for k, v in (
                    ("baseline_stage4_5b", _summarize("baseline_stage4_5b")),
                    ("model_based_stage7", _summarize("model_based_stage7")),
                )
                if v is not None
            },
            "trials": trial_rows,
        }

        out_dir = self.paths.root_dir / "artifacts" / "stage8" / "experiments"
        out_dir.mkdir(parents=True, exist_ok=True)
        json_path = out_dir / f"{exp_id}.json"
        csv_path = out_dir / f"{exp_id}.csv"
        json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        csv_path.write_bytes(self._trials_csv(trial_rows))
        report["_file_path"] = str(json_path)
        report["_csv_path"] = str(csv_path)
        return report

    @staticmethod
    def _trials_csv(rows: list[dict[str, Any]]) -> bytes:
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(["trial_id", "category", "instruction", "method", "success", "status", "error_m", "safety_stops", "recovery_attempts", "planning_ms", "exec_s"])
        for r in rows:
            for mkey in ("baseline_stage4_5b", "model_based_stage7"):
                m = r.get(mkey)
                if not isinstance(m, dict):
                    continue
                w.writerow([
                    r["trial_id"],
                    r["category"],
                    r["instruction"],
                    mkey,
                    m.get("success", ""),
                    m.get("status", ""),
                    m.get("camera_placement_error_m", ""),
                    m.get("safety_stops", ""),
                    m.get("recovery_attempts", ""),
                    m.get("planning_time_ms", ""),
                    m.get("execution_time_s", ""),
                ])
        return buf.getvalue().encode("utf-8")
