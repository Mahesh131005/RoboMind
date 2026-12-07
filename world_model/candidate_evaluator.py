"""Stage 7 world-model candidate evaluation using <=0.50s Stage 6 rollouts & runtime state."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from configs import PathConfig
from perception.scene_understanding import SceneObservation
from planning.candidate_generator import CandidatePlan
from planning.geometry import PlanningConfig
from planning.schemas import PrimitiveAction
from robotics.grasp_planner import GraspConfig, GraspPlanner
from robotics.ik_solver import DampedLeastSquaresIKSolver
from robotics.robot_state import RobotState, inspect_robot_kinematics
from robotics.trajectory import TrajectoryConfig, generate_cartesian_trajectory
from world_model.prediction_policy import BaselineAwarePredictionPolicy, PredictionMethod
from world_model.predictor import WorldModelPredictor
from world_model.schemas import CUBE_ORDER, PredictedWorldState, RobotAction, WorldObjectState, WorldState
from world_model.state_encoder import RuntimeObservationEncoder


@dataclass(frozen=True)
class CandidateEvaluation:
    """Structured Stage 6 world-model evaluation record for one CandidatePlan."""

    candidate_id: str
    predicted_final_state: PredictedWorldState | None
    predicted_goal_distance: float
    predicted_collision_risk: float
    uncertainty_score: float
    model_disagreement: dict[str, Any]
    prediction_horizon: float
    feasibility_status: str  # FEASIBLE, HIGH_UNCERTAINTY_WARNING, COLLISION_RISK_REJECTED, INFEASIBLE
    prediction_method_used: str = PredictionMethod.LEARNED_WORLD_MODEL.value
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "predicted_goal_distance": round(float(self.predicted_goal_distance), 5),
            "predicted_collision_risk": round(float(self.predicted_collision_risk), 5),
            "uncertainty_score": round(float(self.uncertainty_score), 5),
            "model_disagreement": dict(self.model_disagreement),
            "prediction_horizon": round(float(self.prediction_horizon), 4),
            "feasibility_status": self.feasibility_status,
            "prediction_method_used": self.prediction_method_used,
            "warnings": list(self.warnings),
            "predicted_final_state": (
                self.predicted_final_state.to_dict() if self.predicted_final_state is not None else None
            ),
        }


class CandidateWorldModelEvaluator:
    """Evaluates geometrically feasible CandidatePlans using bounded <=0.50s rollouts.

    Strictly operates from runtime RGB-D WorldState and isolated robot IK/FK;
    never accesses simulator object ground truth.
    """

    def __init__(
        self,
        predictor: WorldModelPredictor,
        robot_model: mujoco.MjModel,
        policy: BaselineAwarePredictionPolicy | None = None,
        planning_config: PlanningConfig | None = None,
        stage7_config_path: Path | str | None = None,
    ) -> None:
        self.predictor = predictor
        self.robot_model = robot_model
        self.policy = policy or BaselineAwarePredictionPolicy()
        self.planning_config = planning_config or PlanningConfig.from_json()
        self.kinematics = inspect_robot_kinematics(robot_model)
        self.ik_solver = DampedLeastSquaresIKSolver(robot_model, kinematics=self.kinematics)
        self.grasp_planner = GraspPlanner(GraspConfig.from_json())

        cfg_p = (
            Path(stage7_config_path)
            if stage7_config_path is not None
            else PathConfig().configs_dir / "stage7_config.json"
        )
        raw = json.loads(cfg_p.read_text(encoding="utf-8")) if cfg_p.is_file() else {}
        pr = raw.get("prediction", {})
        rs = raw.get("risk_scoring", {})
        self.step_horizon_s = float(pr.get("step_horizon_s", 0.10))
        self.max_rollout_steps = min(5, int(pr.get("max_rollout_steps", 5)))
        self.high_unc_threshold_m = float(pr.get("high_pos_std_threshold_m", 0.005))
        self.collision_prox_m = float(rs.get("collision_proximity_threshold_m", 0.052))

    def _build_short_rollout_window(
        self,
        world_state: WorldState,
        candidate: CandidatePlan,
    ) -> tuple[WorldState, list[RobotAction], tuple[float, float, float] | None]:
        """Construct a bounded <=0.50s action rollout window from current runtime state or placement descent."""
        task = candidate.action_plan.tasks[0]
        ee_rot = np.asarray(world_state.end_effector_orientation, dtype=np.float64)
        subj_id = task.subject_object_id
        dt_sim = float(self.robot_model.opt.timestep)
        tcfg = TrajectoryConfig(dt=dt_sim)
        stride = max(1, int(round(self.step_horizon_s / dt_sim)))

        # For PICK_UP tasks, roll out immediate pre-grasp approach / grasp <= 0.50s from current pose.
        if task.placement_pose is None:
            grasp = self.grasp_planner.plan_top_down_grasp(
                subj_id, task.pick_pose.as_tuple(), ee_rot
            )
            traj, _ = generate_cartesian_trajectory(
                start_position=np.asarray(world_state.end_effector_position, dtype=np.float64),
                target_position=grasp.pre_grasp_hand_pos,
                start_qpos=np.asarray(world_state.robot_joint_positions, dtype=np.float64),
                ik_solver=self.ik_solver,
                target_orientation=ee_rot,
                config=tcfg,
                duration=self.max_rollout_steps * self.step_horizon_s,
            )
            actions: list[RobotAction] = []
            for idx in range(stride, traj.num_steps, stride):
                if len(actions) >= self.max_rollout_steps:
                    break
                actions.append(
                    RobotAction(
                        primitive_action=PrimitiveAction.APPROACH_OBJECT,
                        subject_object_id=subj_id,
                        target_joint_positions=tuple(float(v) for v in traj.positions[idx]),
                        target_gripper_width=0.080,
                        duration_seconds=self.step_horizon_s,
                        optional_target_pose=tuple(float(v) for v in grasp.pre_grasp_hand_pos),  # type: ignore[arg-type]
                    )
                )
            while len(actions) < self.max_rollout_steps:
                actions.append(
                    RobotAction(
                        primitive_action=PrimitiveAction.APPROACH_OBJECT,
                        subject_object_id=subj_id,
                        target_joint_positions=tuple(float(v) for v in traj.positions[-1]),
                        target_gripper_width=0.080,
                        duration_seconds=self.step_horizon_s,
                        optional_target_pose=tuple(float(v) for v in grasp.pre_grasp_hand_pos),  # type: ignore[arg-type]
                    )
                )
            subj_obj = world_state.get_object(subj_id)
            goal = subj_obj.position_world if subj_obj is not None else task.pick_pose.as_tuple()
            return world_state, actions[: self.max_rollout_steps], goal

        # For MOVE_OBJECT tasks: evaluate a local 0.50s DESCEND_TO_PLACE + RELEASE window at the candidate's target!
        # This keeps open-loop rollout <= 0.50s (within Stage 6's validated rollout regime) while testing target geometry.
        target_xyz = task.placement_pose.as_tuple()
        transit_p, release_p, _ = self.grasp_planner.compute_place_hand_poses(target_xyz)
        local_start_p = np.array([release_p[0], release_p[1], release_p[2] + 0.05], dtype=np.float64)
        ik_start = self.ik_solver.solve(
            local_start_p,
            np.asarray(world_state.robot_joint_positions, dtype=np.float64),
            target_orientation=ee_rot,
        )
        start_q = ik_start.joint_positions if ik_start.success else np.asarray(world_state.robot_joint_positions, dtype=np.float64)

        # Create observation-derived local window state where held subject cube is inside fingers above target slot.
        shifted_objs: list[WorldObjectState] = []
        for obj in world_state.objects:
            if obj.object_id == subj_id and obj.visible:
                cube_above_target = (
                    float(local_start_p[0]),
                    float(local_start_p[1]),
                    float(local_start_p[2] - self.grasp_planner.config.hand_to_fingertip_center_z_m),
                )
                shifted_objs.append(
                    WorldObjectState(subj_id, cube_above_target, (0.0, 0.0, -0.08), True, obj.object_type)
                )
            else:
                shifted_objs.append(obj)

        local_ws = WorldState(
            timestamp=world_state.timestamp,
            objects=shifted_objs,
            robot_joint_positions=tuple(float(v) for v in start_q),
            robot_joint_velocities=(0.0,) * 7,
            end_effector_position=(float(local_start_p[0]), float(local_start_p[1]), float(local_start_p[2])),
            end_effector_orientation=world_state.end_effector_orientation,
            gripper_width=0.050,
            observation_validity=dict(world_state.observation_validity),
            observation_source=world_state.observation_source,
        )

        traj, _ = generate_cartesian_trajectory(
            start_position=local_start_p,
            target_position=release_p,
            start_qpos=start_q,
            ik_solver=self.ik_solver,
            target_orientation=ee_rot,
            config=tcfg,
            duration=0.40,
        )
        actions = []
        for idx in range(stride, traj.num_steps, stride):
            if len(actions) >= 4:
                break
            actions.append(
                RobotAction(
                    primitive_action=PrimitiveAction.DESCEND_TO_PLACE,
                    subject_object_id=subj_id,
                    target_joint_positions=tuple(float(v) for v in traj.positions[idx]),
                    target_gripper_width=0.050,
                    duration_seconds=self.step_horizon_s,
                    optional_target_pose=tuple(float(v) for v in release_p),  # type: ignore[arg-type]
                )
            )
        while len(actions) < 4:
            actions.append(
                RobotAction(
                    primitive_action=PrimitiveAction.DESCEND_TO_PLACE,
                    subject_object_id=subj_id,
                    target_joint_positions=tuple(float(v) for v in traj.positions[-1]),
                    target_gripper_width=0.050,
                    duration_seconds=self.step_horizon_s,
                    optional_target_pose=tuple(float(v) for v in release_p),  # type: ignore[arg-type]
                )
            )
        # Step 5 (t = 0.50s): open gripper cleanly
        actions.append(
            RobotAction(
                primitive_action=PrimitiveAction.OPEN_GRIPPER,
                subject_object_id=subj_id,
                target_joint_positions=tuple(float(v) for v in traj.positions[-1]),
                target_gripper_width=0.056,
                duration_seconds=self.step_horizon_s,
                optional_target_pose=tuple(float(v) for v in release_p),  # type: ignore[arg-type]
            )
        )
        return local_ws, actions[: self.max_rollout_steps], target_xyz

    def evaluate_candidate(
        self,
        candidate: CandidatePlan,
        world_state: WorldState,
        consecutive_high_residuals: int = 0,
    ) -> CandidateEvaluation:
        """Evaluate a CandidatePlan via bounded <=0.50s prediction + policy check."""
        if not candidate.is_geometrically_feasible:
            return CandidateEvaluation(
                candidate_id=candidate.candidate_id,
                predicted_final_state=None,
                predicted_goal_distance=float("inf"),
                predicted_collision_risk=1.0,
                uncertainty_score=1.0,
                model_disagreement={},
                prediction_horizon=0.0,
                feasibility_status="INFEASIBLE",
                prediction_method_used=PredictionMethod.GEOMETRY_ONLY_FALLBACK.value,
                warnings=["Candidate failed Stage 4 geometric feasibility checks."],
            )

        task = candidate.action_plan.tasks[0]
        subj_obj = world_state.get_object(task.subject_object_id)
        subj_visible = bool(subj_obj is not None and subj_obj.visible)
        vel_est = bool(world_state.observation_validity.get(f"{task.subject_object_id}_velocity_estimated", False))

        init_ws, actions, goal_xyz = self._build_short_rollout_window(world_state, candidate)
        total_horizon = len(actions) * self.step_horizon_s
        primary_prim = actions[0].primitive_action if actions else PrimitiveAction.APPROACH_OBJECT

        policy_dec = self.policy.select_method(
            primitive_action=primary_prim,
            horizon_s=total_horizon,
            object_visible=subj_visible,
            velocity_estimated=vel_est,
            consecutive_high_residuals=consecutive_high_residuals,
        )

        warnings: list[str] = []
        if policy_dec.method == PredictionMethod.GEOMETRY_ONLY_FALLBACK:
            warnings.append(policy_dec.reason)
            return CandidateEvaluation(
                candidate_id=candidate.candidate_id,
                predicted_final_state=None,
                predicted_goal_distance=0.0 if task.placement_pose is not None else 0.0,
                predicted_collision_risk=0.0,
                uncertainty_score=self.high_unc_threshold_m,
                model_disagreement={"fallback": True, "reason": policy_dec.reason},
                prediction_horizon=total_horizon,
                feasibility_status="HIGH_UNCERTAINTY_WARNING",
                prediction_method_used=policy_dec.method.value,
                warnings=warnings,
            )

        rollout = self.predictor.rollout(init_ws, actions, step_horizon_s=self.step_horizon_s)
        if not rollout or not rollout[-1].success or rollout[-1].predicted_state is None:
            warnings.append("World-model rollout failed; falling back to conservative feasibility.")
            return CandidateEvaluation(
                candidate_id=candidate.candidate_id,
                predicted_final_state=None,
                predicted_goal_distance=0.05,
                predicted_collision_risk=0.25,
                uncertainty_score=self.high_unc_threshold_m * 2.0,
                model_disagreement={"error": rollout[-1].errors if rollout else ["empty rollout"]},
                prediction_horizon=total_horizon,
                feasibility_status="HIGH_UNCERTAINTY_WARNING",
                prediction_method_used=PredictionMethod.GEOMETRY_ONLY_FALLBACK.value,
                warnings=warnings,
            )

        pred_state = rollout[-1].predicted_state
        pred_map = pred_state.object_map()
        pred_subj = pred_map.get(task.subject_object_id)

        # Compute predicted goal distance (using candidate placement pose for MOVE_OBJECT).
        if task.placement_pose is not None and goal_xyz is not None and pred_subj is not None and pred_subj.visible:
            # Measure agreement between predicted local release outcome and intended goal XY + tabletop Z.
            goal_dist = float(np.linalg.norm(np.array(pred_subj.position_world[:2]) - np.array(goal_xyz[:2])))
        elif goal_xyz is not None and pred_subj is not None and pred_subj.visible:
            goal_dist = float(np.linalg.norm(np.array(pred_subj.position_world) - np.array(goal_xyz)))
        else:
            goal_dist = 0.05

        # Collision & boundary risk across predicted objects AND candidate target neighborhood.
        min_sep = float("inf")
        check_pt = np.array(goal_xyz[:2], dtype=np.float64) if goal_xyz is not None else None
        for cid in CUBE_ORDER:
            if cid == task.subject_object_id:
                continue
            other = pred_map.get(cid)
            if other is None or not other.visible:
                continue
            is_intentional_stack_base = bool(
                task.spatial_relation is not None
                and task.spatial_relation.value == "ON"
                and cid == task.destination_object_id
                and goal_xyz is not None
                and abs(float(goal_xyz[2]) - float(other.position_world[2])) >= 0.035
            )
            if is_intentional_stack_base:
                continue
            if pred_subj is not None and pred_subj.visible:
                d_pred = float(np.linalg.norm(np.array(pred_subj.position_world[:2]) - np.array(other.position_world[:2])))
                min_sep = min(min_sep, d_pred)
            if check_pt is not None and task.placement_pose is not None:
                d_tgt = float(np.linalg.norm(check_pt - np.array(other.position_world[:2])))
                min_sep = min(min_sep, d_tgt)

        if min_sep == float("inf"):
            min_sep = 1.0

        # Smooth proximity risk [0..1]: 1.0 if overlap (< 0.050 m), decaying smoothly up to 0.085 m clearance.
        if min_sep < 0.050:
            col_risk = 1.0
        elif min_sep < self.collision_prox_m:
            col_risk = 0.90
        elif min_sep < 0.085:
            col_risk = float(np.clip((0.085 - min_sep) / (0.085 - self.collision_prox_m) * 0.40, 0.0, 0.40))
        else:
            col_risk = 0.0

        cum_stds = pred_state.ensemble_uncertainty.get("cumulative_position_std_m", {})
        unc_score = float(cum_stds.get(task.subject_object_id, pred_state.ensemble_uncertainty.get("max_position_std_m", 0.0)))

        if col_risk >= 0.85:
            status = "COLLISION_RISK_REJECTED"
            warnings.append(f"Predicted minimum cube separation {min_sep*100:.2f} cm poses collision risk.")
        elif unc_score > self.high_unc_threshold_m:
            status = "HIGH_UNCERTAINTY_WARNING"
            warnings.append(f"Empirical uncertainty {unc_score*1000:.2f} mm exceeds threshold {self.high_unc_threshold_m*1000:.2f} mm.")
        else:
            status = "FEASIBLE"

        return CandidateEvaluation(
            candidate_id=candidate.candidate_id,
            predicted_final_state=pred_state,
            predicted_goal_distance=goal_dist,
            predicted_collision_risk=col_risk,
            uncertainty_score=unc_score,
            model_disagreement=dict(pred_state.ensemble_uncertainty),
            prediction_horizon=total_horizon,
            feasibility_status=status,
            prediction_method_used=policy_dec.method.value,
            warnings=warnings,
        )

    def evaluate_all(
        self,
        candidates: list[CandidatePlan],
        scene_observation: SceneObservation,
        robot_state: RobotState,
        encoder: RuntimeObservationEncoder | None = None,
        consecutive_high_residuals: int = 0,
    ) -> tuple[WorldState, list[CandidateEvaluation]]:
        """Encode current runtime RGB-D WorldState and evaluate every CandidatePlan."""
        rt_enc = encoder or RuntimeObservationEncoder()
        ws = rt_enc.encode_world_state(scene_observation, robot_state, update_history=True)
        evals = [
            self.evaluate_candidate(c, ws, consecutive_high_residuals=consecutive_high_residuals)
            for c in candidates
        ]
        return ws, evals
