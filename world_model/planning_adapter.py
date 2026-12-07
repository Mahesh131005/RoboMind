"""Planning preview adapter translating Stage 4/5 actions into WorldModel rollout queries."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import mujoco
import numpy as np

from planning.schemas import ActionPlan, ManipulationTask, PrimitiveAction
from robotics.grasp_planner import GraspConfig, GraspPlanner
from robotics.ik_solver import DampedLeastSquaresIKSolver
from robotics.robot_state import inspect_robot_kinematics
from robotics.trajectory import TrajectoryConfig, generate_cartesian_trajectory
from world_model.predictor import WorldModelPredictor
from world_model.schemas import CUBE_ORDER, PredictionResult, RobotAction, WorldState


@dataclass(frozen=True)
class CandidateRolloutEvaluation:
    """Preview rollout summary comparing candidate plan outcomes against goal poses."""

    plan_id: str
    task_id: str
    subject_object_id: str
    goal_position: tuple[float, float, float] | None
    predicted_final_subject_pos: tuple[float, float, float] | None
    predicted_goal_error_m: float | None
    min_predicted_cube_separation_m: float
    predicted_collision_risk: bool
    max_cumulative_uncertainty_m: float
    num_rollout_steps: int
    step_predictions: list[PredictionResult] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "plan_id": self.plan_id,
            "task_id": self.task_id,
            "subject_object_id": self.subject_object_id,
            "goal_position": list(self.goal_position) if self.goal_position else None,
            "predicted_final_subject_pos": (
                list(self.predicted_final_subject_pos) if self.predicted_final_subject_pos else None
            ),
            "predicted_goal_error_m": self.predicted_goal_error_m,
            "min_predicted_cube_separation_m": round(self.min_predicted_cube_separation_m, 5),
            "predicted_collision_risk": self.predicted_collision_risk,
            "max_cumulative_uncertainty_m": round(self.max_cumulative_uncertainty_m, 5),
            "num_rollout_steps": self.num_rollout_steps,
        }


class PlanningWorldModelAdapter:
    """Read-only Stage 6 preview adapter: converts Stage 4/5 candidates to RobotActions and rolls forward.

    Does NOT alter Stage 4/5 execution or autonomously control the simulated robot (deferred to Stage 7).
    """

    def __init__(
        self,
        predictor: WorldModelPredictor,
        robot_model: mujoco.MjModel,
        grasp_config: GraspConfig | None = None,
    ) -> None:
        self.predictor = predictor
        self.robot_model = robot_model
        self.kinematics = inspect_robot_kinematics(robot_model)
        self.ik_solver = DampedLeastSquaresIKSolver(robot_model, kinematics=self.kinematics)
        self.grasp_planner = GraspPlanner(grasp_config or GraspConfig.from_json())

    def task_to_robot_actions(
        self,
        initial_world_state: WorldState,
        task: ManipulationTask,
        step_horizon_s: float = 0.10,
    ) -> list[RobotAction]:
        """Convert a Stage 4 ``ManipulationTask`` into kinematic ``0.10 s`` ``RobotAction`` steps."""
        ee_rot = np.asarray(initial_world_state.end_effector_orientation, dtype=np.float64)
        grasp_plan = self.grasp_planner.plan_top_down_grasp(
            task.subject_object_id,
            task.pick_pose.as_tuple(),
            top_down_orientation=ee_rot,
        )

        # Build key Cartesian segments (either pick-only or pick-and-place)
        segments: list[tuple[PrimitiveAction, np.ndarray, float, float]] = [
            (PrimitiveAction.APPROACH_OBJECT, grasp_plan.pre_grasp_hand_pos, 0.080, 0.8),
            (PrimitiveAction.DESCEND_TO_GRASP, grasp_plan.grasp_hand_pos, 0.080, 0.6),
            (PrimitiveAction.CLOSE_GRIPPER, grasp_plan.grasp_hand_pos, 0.050, 0.2),
            (PrimitiveAction.LIFT_OBJECT, grasp_plan.lift_hand_pos, 0.050, 0.6),
        ]
        if task.placement_pose is not None:
            transit_p, release_p, retreat_p = self.grasp_planner.compute_place_hand_poses(
                task.placement_pose.as_tuple()
            )
            segments.extend(
                [
                    (PrimitiveAction.MOVE_TO_TARGET, transit_p, 0.050, 0.9),
                    (PrimitiveAction.DESCEND_TO_PLACE, release_p, 0.050, 0.6),
                    (PrimitiveAction.OPEN_GRIPPER, release_p, 0.056, 0.2),
                    (PrimitiveAction.RETREAT, retreat_p, 0.056, 0.6),
                ]
            )

        curr_q = np.asarray(initial_world_state.robot_joint_positions, dtype=np.float64)
        curr_p = np.asarray(initial_world_state.end_effector_position, dtype=np.float64)
        dt_sim = float(self.robot_model.opt.timestep)
        stride = max(1, int(round(step_horizon_s / dt_sim)))
        tcfg = TrajectoryConfig(dt=dt_sim)
        actions: list[RobotAction] = []

        for prim, tgt_p, tgt_w, seg_dur in segments:
            if prim in {PrimitiveAction.CLOSE_GRIPPER, PrimitiveAction.OPEN_GRIPPER}:
                n_slices = max(1, int(round(seg_dur / step_horizon_s)))
                for _ in range(n_slices):
                    actions.append(
                        RobotAction(
                            primitive_action=prim,
                            subject_object_id=task.subject_object_id,
                            target_joint_positions=tuple(float(v) for v in curr_q),
                            target_gripper_width=float(tgt_w),
                            duration_seconds=step_horizon_s,
                            optional_target_pose=tuple(float(v) for v in tgt_p),  # type: ignore[arg-type]
                        )
                    )
                continue

            traj, _ = generate_cartesian_trajectory(
                start_position=curr_p,
                target_position=tgt_p,
                start_qpos=curr_q,
                ik_solver=self.ik_solver,
                target_orientation=ee_rot,
                config=tcfg,
                duration=seg_dur,
            )
            for idx in range(stride, traj.num_steps, stride):
                actions.append(
                    RobotAction(
                        primitive_action=prim,
                        subject_object_id=task.subject_object_id,
                        target_joint_positions=tuple(float(v) for v in traj.positions[idx]),
                        target_gripper_width=float(tgt_w),
                        duration_seconds=step_horizon_s,
                        optional_target_pose=tuple(float(v) for v in tgt_p),  # type: ignore[arg-type]
                    )
                )
            if (traj.num_steps - 1) % stride != 0 or traj.num_steps <= stride:
                actions.append(
                    RobotAction(
                        primitive_action=prim,
                        subject_object_id=task.subject_object_id,
                        target_joint_positions=tuple(float(v) for v in traj.positions[-1]),
                        target_gripper_width=float(tgt_w),
                        duration_seconds=step_horizon_s,
                        optional_target_pose=tuple(float(v) for v in tgt_p),  # type: ignore[arg-type]
                    )
                )
            curr_q = traj.positions[-1].copy()
            curr_p = tgt_p.copy()

        return actions

    def evaluate_task_candidate(
        self,
        initial_world_state: WorldState,
        plan: ActionPlan,
        task_index: int = 0,
        step_horizon_s: float = 0.10,
    ) -> CandidateRolloutEvaluation:
        """Roll the predictive world model over a single Stage 4 ``ManipulationTask`` candidate."""
        if task_index < 0 or task_index >= len(plan.tasks):
            raise IndexError(f"task_index {task_index} out of range for plan with {len(plan.tasks)} tasks")
        task = plan.tasks[task_index]
        actions = self.task_to_robot_actions(initial_world_state, task, step_horizon_s=step_horizon_s)
        rollout_res = self.predictor.rollout(initial_world_state, actions, step_horizon_s=step_horizon_s)

        final_state = rollout_res[-1].predicted_state if rollout_res and rollout_res[-1].success else None
        subj_final: tuple[float, float, float] | None = None
        goal_pos: tuple[float, float, float] | None = (
            task.placement_pose.as_tuple() if task.placement_pose is not None else None
        )
        goal_err: float | None = None
        min_sep = float("inf")
        max_unc = 0.0

        if final_state is not None:
            omap = final_state.object_map()
            if task.subject_object_id in omap and omap[task.subject_object_id].visible:
                subj_final = omap[task.subject_object_id].position_world
                if goal_pos is not None:
                    goal_err = float(np.linalg.norm(np.array(subj_final) - np.array(goal_pos)))

            vis_pts = [np.array(omap[c].position_world) for c in CUBE_ORDER if c in omap and omap[c].visible]
            for i in range(len(vis_pts)):
                for j in range(i + 1, len(vis_pts)):
                    d = float(np.linalg.norm(vis_pts[i][:2] - vis_pts[j][:2]))
                    if d < min_sep:
                        min_sep = d

            cum_map = final_state.ensemble_uncertainty.get("cumulative_position_std_m", {})
            if cum_map:
                max_unc = float(max(cum_map.values()))

        if min_sep == float("inf"):
            min_sep = 1.0

        return CandidateRolloutEvaluation(
            plan_id=plan.plan_id,
            task_id=task.task_id,
            subject_object_id=task.subject_object_id,
            goal_position=goal_pos,
            predicted_final_subject_pos=subj_final,
            predicted_goal_error_m=goal_err,
            min_predicted_cube_separation_m=min_sep,
            predicted_collision_risk=(min_sep < 0.050),
            max_cumulative_uncertainty_m=max_unc,
            num_rollout_steps=len(rollout_res),
            step_predictions=rollout_res,
        )
