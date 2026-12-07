"""Runtime prediction interface and multi-step rollout for Stage 6 world model.

Strictly uses observation-derived WorldState inputs and kinematic robot forward updates;
never accesses hidden MuJoCo object positions or velocities.
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Sequence

import mujoco
import numpy as np

from configs import PathConfig
from robotics.robot_state import forward_kinematics, inspect_robot_kinematics
from world_model.action_encoder import ActionEncoder
from world_model.ensemble import WorldModelEnsemble
from world_model.schemas import (
    CUBE_ORDER,
    PredictedWorldState,
    PredictionResult,
    RobotAction,
    WorldObjectState,
    WorldState,
)
from world_model.state_encoder import StateFeatureEncoder


class WorldModelPredictor:
    """Clean runtime inference interface for action-conditioned future state prediction."""

    def __init__(
        self,
        ensemble: WorldModelEnsemble,
        robot_model: mujoco.MjModel | None = None,
        trained_horizon_s: float = 0.10,
    ) -> None:
        self.ensemble = ensemble
        self.robot_model = robot_model
        self.trained_horizon_s = float(trained_horizon_s)
        self._kinematics = inspect_robot_kinematics(robot_model) if robot_model is not None else None
        self._fk_data = mujoco.MjData(robot_model) if robot_model is not None else None

    @classmethod
    def from_checkpoint_dir(
        cls,
        checkpoint_dir: Path | str | None = None,
        device: str = "auto",
        robot_model: mujoco.MjModel | None = None,
        trained_horizon_s: float = 0.10,
    ) -> WorldModelPredictor:
        ckpt = (
            Path(checkpoint_dir)
            if checkpoint_dir is not None
            else PathConfig().root_dir / "artifacts" / "stage6" / "checkpoints"
        )
        ensemble = WorldModelEnsemble.load(ckpt, device=device)
        return cls(ensemble=ensemble, robot_model=robot_model, trained_horizon_s=trained_horizon_s)

    def _validate_inputs(
        self,
        world_state: WorldState,
        robot_action: RobotAction,
        prediction_horizon: float,
    ) -> list[str]:
        errs: list[str] = []
        if not isinstance(world_state, WorldState):
            errs.append(f"world_state must be a WorldState instance, got {type(world_state)!r}")
        if not isinstance(robot_action, RobotAction):
            errs.append(f"robot_action must be a RobotAction instance, got {type(robot_action)!r}")
        if not math.isfinite(float(prediction_horizon)) or float(prediction_horizon) <= 0.0:
            errs.append(f"prediction_horizon must be > 0 and finite, got {prediction_horizon!r}")
        if isinstance(world_state, WorldState) and world_state.observation_source == "offline_simulator":
            # Allowed only when caller explicitly runs offline evaluation; warn or flag if unexpected.
            pass
        return errs

    def _advance_robot_world_state(
        self,
        world_state: WorldState,
        robot_action: RobotAction,
        predicted_objects: list[WorldObjectState],
        next_timestamp: float,
    ) -> WorldState:
        """Advance only robot kinematics cleanly (no simulator cube truth access)."""
        curr_q = np.asarray(world_state.robot_joint_positions, dtype=np.float64)
        next_q = np.asarray(robot_action.target_joint_positions, dtype=np.float64)
        dt = max(1e-3, float(robot_action.duration_seconds))
        next_qvel = (next_q - curr_q) / dt

        if self.robot_model is not None and self._fk_data is not None and self._kinematics is not None:
            ee_pos, ee_rot, _ = forward_kinematics(
                self.robot_model,
                next_q,
                kinematics=self._kinematics,
                scratch_data=self._fk_data,
            )
            ee_pos_t = (float(ee_pos[0]), float(ee_pos[1]), float(ee_pos[2]))
            ee_rot_t = tuple(tuple(float(ee_rot[r, c]) for c in range(3)) for r in range(3))
        elif robot_action.optional_target_pose is not None:
            ee_pos_t = robot_action.optional_target_pose
            ee_rot_t = world_state.end_effector_orientation
        else:
            ee_pos_t = world_state.end_effector_position
            ee_rot_t = world_state.end_effector_orientation

        return WorldState(
            timestamp=next_timestamp,
            objects=predicted_objects,
            robot_joint_positions=tuple(float(v) for v in next_q),
            robot_joint_velocities=tuple(float(v) for v in next_qvel),
            end_effector_position=ee_pos_t,
            end_effector_orientation=ee_rot_t,  # type: ignore[arg-type]
            gripper_width=float(robot_action.target_gripper_width),
            observation_validity=dict(world_state.observation_validity),
            observation_source=world_state.observation_source,
        )

    def predict(
        self,
        world_state: WorldState,
        robot_action: RobotAction,
        prediction_horizon: float | None = None,
    ) -> PredictionResult:
        """Predict next object states and empirical uncertainty for a single action step."""
        t0 = time.perf_counter()
        horizon = self.trained_horizon_s if prediction_horizon is None else float(prediction_horizon)
        errs = self._validate_inputs(world_state, robot_action, horizon)
        if errs:
            return PredictionResult(
                success=False,
                predicted_state=None,
                inference_time_ms=(time.perf_counter() - t0) * 1000.0,
                confidence_information={"device": str(self.ensemble.device)},
                errors=errs,
            )

        try:
            state_vec = StateFeatureEncoder.encode(world_state)
            action_vec = ActionEncoder.encode(robot_action)
            vis_mask = world_state.visibility_mask(CUBE_ORDER)
            ens_out = self.ensemble.predict_batch(state_vec, action_vec, visibility_masks=vis_mask)
        except Exception as exc:
            return PredictionResult(
                success=False,
                predicted_state=None,
                inference_time_ms=(time.perf_counter() - t0) * 1000.0,
                confidence_information={"device": str(self.ensemble.device)},
                errors=[str(exc)],
            )

        scale = horizon / self.trained_horizon_s
        warnings: list[str] = []
        if abs(horizon - self.trained_horizon_s) > 1e-3:
            warnings.append(
                f"Requested prediction_horizon={horizon:.3f}s differs from trained step horizon "
                f"{self.trained_horizon_s:.3f}s; displacement linearly scaled by {scale:.2f}x."
            )

        obj_map = world_state.object_map()
        pred_objects: list[WorldObjectState] = []
        per_obj_unc: dict[str, dict[str, float]] = {}

        for i, cid in enumerate(CUBE_ORDER):
            src_obj = obj_map.get(cid)
            vis = bool(src_obj is not None and src_obj.visible)
            if vis and src_obj is not None:
                dp = ens_out.mean_delta_pos[0, i] * scale
                nv = ens_out.mean_next_vel[0, i]
                new_pos = (
                    float(src_obj.position_world[0] + dp[0]),
                    float(src_obj.position_world[1] + dp[1]),
                    float(src_obj.position_world[2] + dp[2]),
                )
                new_vel = (float(nv[0]), float(nv[1]), float(nv[2]))
            else:
                new_pos = (0.0, 0.0, 0.0)
                new_vel = (0.0, 0.0, 0.0)
                warnings.append(f"Object {cid!r} was not visible in input WorldState; slot masked.")

            pred_objects.append(
                WorldObjectState(
                    object_id=cid,
                    position_world=new_pos,
                    linear_velocity=new_vel,
                    visible=vis,
                    object_type="cube",
                )
            )
            per_obj_unc[cid] = {
                "position_std_m": float(ens_out.pos_std_per_object[0, i] * scale),
                "velocity_std_m_s": float(ens_out.vel_std_per_object[0, i]),
                "position_var_xyz": [float(v * (scale**2)) for v in ens_out.pos_var[0, i]],
                "high_uncertainty": bool(ens_out.high_uncertainty_mask[0, i]),
            }

        high_objs = list(ens_out.high_uncertainty_objects[0])
        if high_objs:
            warnings.append(f"High ensemble disagreement detected for: {high_objs}")

        max_pos_std = float(np.max(ens_out.pos_std_per_object[0]) * scale)
        mean_pos_std = float(np.mean(ens_out.pos_std_per_object[0]) * scale)

        pred_state = PredictedWorldState(
            predicted_timestamp=float(world_state.timestamp + horizon),
            predicted_objects=pred_objects,
            prediction_horizon_seconds=horizon,
            ensemble_uncertainty={
                "uncertainty_type": "empirical_ensemble_disagreement",
                "is_calibrated_probability": False,
                "num_models": self.ensemble.num_members,
                "max_position_std_m": max_pos_std,
                "mean_position_std_m": mean_pos_std,
                "high_uncertainty_objects": high_objs,
                "per_object": per_obj_unc,
            },
            warnings=warnings,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return PredictionResult(
            success=True,
            predicted_state=pred_state,
            inference_time_ms=elapsed_ms,
            confidence_information={
                "device": str(self.ensemble.device),
                "ensemble_size": self.ensemble.num_members,
                "max_position_std_m": max_pos_std,
                "is_high_uncertainty": bool(high_objs),
                "observation_source": world_state.observation_source,
            },
            errors=[],
        )

    def rollout(
        self,
        initial_world_state: WorldState,
        actions: Sequence[RobotAction],
        step_horizon_s: float | None = None,
    ) -> list[PredictionResult]:
        """Roll future world states sequentially across a sequence of candidate RobotActions."""
        if not actions:
            raise ValueError("rollout requires at least one RobotAction")
        dt = self.trained_horizon_s if step_horizon_s is None else float(step_horizon_s)

        curr_ws = initial_world_state
        results: list[PredictionResult] = []
        cum_pos_var = np.zeros(len(CUBE_ORDER), dtype=np.float64)

        for act in actions:
            res = self.predict(curr_ws, act, prediction_horizon=dt)
            results.append(res)
            if not res.success or res.predicted_state is None:
                break
            # Accumulate empirical per-step variance to track multi-step disagreement growth.
            per_obj = res.predicted_state.ensemble_uncertainty["per_object"]
            for i, cid in enumerate(CUBE_ORDER):
                step_std = float(per_obj[cid]["position_std_m"])
                cum_pos_var[i] += step_std * step_std
            res.predicted_state.ensemble_uncertainty["cumulative_position_std_m"] = {
                cid: float(math.sqrt(cum_pos_var[i])) for i, cid in enumerate(CUBE_ORDER)
            }
            curr_ws = self._advance_robot_world_state(
                curr_ws,
                act,
                res.predicted_state.predicted_objects,
                res.predicted_state.predicted_timestamp,
            )

        return results
