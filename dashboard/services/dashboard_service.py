"""High-level orchestration service aggregating artifacts, metrics, and world-model demos."""

from __future__ import annotations

import logging
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

from dashboard.services.artifact_service import ArtifactService, ExecutionRecordSummary
from dashboard.services.simulation_service import SessionSimulationContext
from language.schemas import ActionType, RelativeDirection, SpatialRelation
from planning.schemas import PrimitiveAction
from robotics.ik_solver import DampedLeastSquaresIKSolver
from robotics.robot_state import read_robot_state
from robotics.trajectory import TrajectoryConfig, generate_cartesian_trajectory
from world_model import RobotAction, RuntimeObservationEncoder

logger = logging.getLogger("robomind.dashboard.service")


class DashboardService:
    """Aggregates real project metrics, Stage 6 research views, and controlled predictions."""

    def __init__(
        self,
        artifact_service: ArtifactService | None = None,
        root_dir: Path | str | None = None,
    ) -> None:
        self.artifacts = artifact_service or ArtifactService(root_dir=root_dir)
        self._cached_test_count: int | None = None

    def discover_test_count(self, force_refresh: bool = False) -> int | None:
        """Query pytest item count without hardcoding (returns None if unavailable)."""
        if self._cached_test_count is not None and not force_refresh:
            return self._cached_test_count
        if "PYTEST_CURRENT_TEST" in os.environ and not force_refresh:
            return None
        try:
            proc = subprocess.run(
                [sys.executable, "-m", "pytest", "--collect-only", "-q"],
                cwd=str(self.artifacts.root_dir),
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            if proc.returncode not in (0, 5):
                return None
            count = sum(1 for ln in proc.stdout.splitlines() if "::" in ln or "<Function " in ln)
            self._cached_test_count = count if count > 0 else None
            return self._cached_test_count
        except Exception as exc:
            logger.warning("Could not collect pytest item count: %s", exc)
            return None

    def count_completed_stages(self) -> int:
        """Count verified stage milestones dynamically from docs/ and dashboard package."""
        docs_dir = self.artifacts.root_dir / "docs"
        stage_docs = list(docs_dir.glob("STAGE_*.md")) if docs_dir.is_dir() else []
        # Stage 0 foundation + STAGE_1..STAGE_7 docs + Stage 8 dashboard package
        stage_nums = set()
        if (self.artifacts.root_dir / "configs" / "settings.py").is_file():
            stage_nums.add("0")
        for p in stage_docs:
            tag = p.stem.replace("STAGE_", "")
            if tag.startswith("5"):
                tag = "5"
            stage_nums.add(tag)
        if (self.artifacts.root_dir / "dashboard" / "app.py").is_file():
            stage_nums.add("8")
        return len(stage_nums)

    def get_system_overview(self, collect_tests: bool = False) -> dict[str, Any]:
        """Load Page 1 metrics from real configs, artifacts, and execution logs."""
        s6 = self.artifacts.load_stage6_artifacts()
        s7_paired = self.artifacts.load_stage7_paired_report()
        history = self.artifacts.load_execution_history()

        dataset_meta = s6.get("dataset_metadata") or {}
        ensemble_cfg = s6.get("ensemble_config") or {}
        eval_report = s6.get("evaluation_report") or {}

        wm = eval_report.get("world_model") or {}
        pers = eval_report.get("persistence_baseline") or {}
        cv = eval_report.get("constant_velocity_baseline") or {}
        bcomp = eval_report.get("baseline_comparison") or {}
        lat = eval_report.get("inference_latency") or {}

        s5b_records = [r for r in history if r.source_stage == "Stage 5B"]
        four_cube_runs = [r for r in s5b_records if r.total_tasks >= 4]
        four_cube_success = sum(1 for r in four_cube_runs if r.success)

        s7_sum = (s7_paired or {}).get("summary") or {}
        s7_base = s7_sum.get("baseline_stage4_5b") or {}
        s7_mb = s7_sum.get("model_based_stage7") or {}

        test_count = self.discover_test_count() if collect_tests else self._cached_test_count

        return {
            "system_metrics": {
                "completed_stages": self.count_completed_stages(),
                "total_automated_tests": test_count,
                "ensemble_members": ensemble_cfg.get("num_members"),
                "physics_transitions": dataset_meta.get("total_transitions"),
                "supported_primitive_actions": len(PrimitiveAction),
                "supported_task_action_types": len(ActionType),
                "supported_spatial_relations": len(SpatialRelation),
                "supported_relative_directions": len(RelativeDirection),
            },
            "model_performance": {
                "position_mae_m": wm.get("position_mae_m"),
                "position_rmse_m": wm.get("position_rmse_m"),
                "persistence_mae_m": pers.get("position_mae_m"),
                "constant_velocity_mae_m": cv.get("position_mae_m"),
                "mae_vs_persistence_pct": bcomp.get("mae_improvement_vs_persistence_pct"),
                "mae_vs_constant_velocity_pct": bcomp.get("mae_improvement_vs_constant_velocity_pct"),
                "cuda_single_step_mean_ms": lat.get("single_step_mean_ms"),
                "cuda_single_step_p95_ms": lat.get("single_step_p95_ms"),
                "device_used": eval_report.get("device_used"),
            },
            "robotics_performance": {
                "stage5b_total_runs": len(s5b_records),
                "stage5b_success_runs": sum(1 for r in s5b_records if r.success),
                "four_cube_trials": len(four_cube_runs),
                "four_cube_successes": four_cube_success,
                "stage7_paired_trials": (s7_paired or {}).get("num_paired_trials"),
                "stage7_baseline_success_rate": s7_base.get("success_rate"),
                "stage7_model_based_success_rate": s7_mb.get("success_rate"),
                "stage7_baseline_safety_stops": s7_base.get("total_safety_stops"),
                "stage7_model_based_safety_stops": s7_mb.get("total_safety_stops"),
                "stage7_recovery_attempts": s7_mb.get("total_recovery_attempts"),
                "stage7_recovery_success_rate": s7_mb.get("recovery_success_rate"),
            },
            "recent_history": history[:8],
        }

    def run_controlled_world_model_prediction(
        self,
        ctx: SessionSimulationContext,
        target_object_id: str,
        action_mode: str = "LIFT_PROBE",
        horizon_steps: int = 5,
    ) -> dict[str, Any]:
        """Execute a strictly bounded runtime state-space prediction demo (no sim truth, no training)."""
        with ctx.lock:
            scene_obs = ctx.refresh_perception(save_artifacts=False)
            rstate = read_robot_state(ctx.runner.model, ctx.runner.data)
            encoder = RuntimeObservationEncoder()
            ws0 = encoder.encode_world_state(scene_obs, rstate)
            planner = ctx._ensure_planner()
            predictor = planner.predictor

            ik = DampedLeastSquaresIKSolver(ctx.runner.model)
            ee0 = rstate.end_effector_position.copy()
            ee_rot = rstate.end_effector_orientation.copy()
            if action_mode == "LIFT_PROBE":
                target_ee = ee0 + np.array([0.0, 0.0, 0.08], dtype=np.float64)
                prim = PrimitiveAction.LIFT_OBJECT
            elif action_mode == "DESCEND_PROBE":
                target_ee = ee0 + np.array([0.0, 0.0, -0.06], dtype=np.float64)
                prim = PrimitiveAction.DESCEND_TO_PLACE
            else:
                target_ee = ee0 + np.array([0.0, 0.08, 0.0], dtype=np.float64)
                prim = PrimitiveAction.MOVE_TO_TARGET

            steps = max(1, min(int(horizon_steps), 5))
            traj, _ = generate_cartesian_trajectory(
                start_position=ee0,
                target_position=target_ee,
                start_qpos=rstate.joint_positions,
                ik_solver=ik,
                target_orientation=ee_rot,
                config=TrajectoryConfig(dt=float(ctx.runner.model.opt.timestep)),
                duration=0.10 * steps,
            )
            stride = max(1, traj.num_steps // steps)
            actions: list[RobotAction] = []
            for idx in range(steps):
                q_idx = min(traj.num_steps - 1, (idx + 1) * stride - 1)
                actions.append(
                    RobotAction(
                        primitive_action=prim,
                        subject_object_id=target_object_id,
                        target_joint_positions=tuple(float(v) for v in traj.positions[q_idx]),
                        target_gripper_width=float(np.sum(rstate.gripper_state)),
                        duration_seconds=0.10,
                        optional_target_pose=tuple(float(v) for v in target_ee),  # type: ignore[arg-type]
                    )
                )

            rollout = predictor.rollout(ws0, actions, step_horizon_s=0.10)
            traj_points: list[dict[str, Any]] = []
            for step_i, pred in enumerate(rollout, start=1):
                if not pred.success or pred.predicted_state is None:
                    continue
                p_obj = pred.predicted_state.object_map().get(target_object_id)
                per_obj_std = (pred.predicted_state.ensemble_uncertainty or {}).get("per_object", {}).get(
                    target_object_id, {}
                )
                traj_points.append(
                    {
                        "step": step_i,
                        "horizon_s": round(0.10 * step_i, 2),
                        "predicted_xyz": [round(float(v), 4) for v in p_obj.position_world] if p_obj else None,
                        "visible": p_obj.visible if p_obj else False,
                        "position_std_m": per_obj_std.get("position_std_m"),
                        "velocity_std_m_s": per_obj_std.get("velocity_std_m_s"),
                    }
                )

            cur_obj = ws0.get_object(target_object_id)
            return {
                "observation_source": ws0.observation_source,
                "target_object_id": target_object_id,
                "action_mode": action_mode,
                "horizon_s": round(0.10 * steps, 2),
                "device_used": str(predictor.ensemble.device),
                "current_observed_xyz": [round(float(v), 4) for v in cur_obj.position_world] if cur_obj else None,
                "trajectory": traj_points,
                "note": "Action-conditioned state-space prediction over saved Stage 6 ensemble (not video generation).",
            }
