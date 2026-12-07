"""State extraction (Runtime Camera vs. Offline Simulator) and feature vector encoding."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import mujoco
import numpy as np

from perception.scene_understanding import ObjectDetection, SceneObservation
from robotics.robot_state import RobotKinematicsInfo, RobotState, inspect_robot_kinematics, read_robot_state
from world_model.schemas import CUBE_ORDER, WorldObjectState, WorldState


def _build_state_feature_names(object_order: tuple[str, ...] = CUBE_ORDER) -> tuple[str, ...]:
    names: list[str] = []
    for i in range(7):
        names.append(f"robot_qpos_{i}")
    for i in range(7):
        names.append(f"robot_qvel_{i}")
    names.extend(["ee_pos_x", "ee_pos_y", "ee_pos_z"])
    for r in range(3):
        for c in range(3):
            names.append(f"ee_rot_{r}{c}")
    names.append("gripper_width")
    for cid in object_order:
        names.extend(
            [
                f"{cid}_pos_x",
                f"{cid}_pos_y",
                f"{cid}_pos_z",
                f"{cid}_vel_x",
                f"{cid}_vel_y",
                f"{cid}_vel_z",
                f"{cid}_visible",
            ]
        )
    for cid in object_order:
        names.extend(
            [
                f"{cid}_ee_delta_x",
                f"{cid}_ee_delta_y",
                f"{cid}_ee_delta_z",
                f"{cid}_ee_dist",
            ]
        )
    return tuple(names)


STATE_FEATURE_NAMES: tuple[str, ...] = _build_state_feature_names(CUBE_ORDER)
STATE_DIM: int = len(STATE_FEATURE_NAMES)  # 71


@dataclass(frozen=True)
class StateEncoderConfig:
    """Configuration for runtime velocity estimation and feature encoding."""

    min_velocity_dt_s: float = 0.005
    max_velocity_dt_s: float = 2.0
    max_estimated_speed_m_s: float = 2.0


class RuntimeObservationEncoder:
    """Builds ``WorldState`` strictly from Stage 2 RGB-D observations and Stage 5A ``RobotState``.

    Never reads MuJoCo ground-truth cube positions or velocities.
    """

    def __init__(self, config: StateEncoderConfig | None = None) -> None:
        self.config = config or StateEncoderConfig()
        self._last_observation: SceneObservation | None = None

    def reset_history(self) -> None:
        """Clear stored observation history (zero-velocity fallback applies on next frame)."""
        self._last_observation = None

    @staticmethod
    def _match_cube_detection(obs: SceneObservation, cube_id: str) -> ObjectDetection | None:
        for det in obs.objects:
            if det.object_id == cube_id:
                return det
        color_key = cube_id.replace("cube_", "").upper()
        for det in obs.objects:
            if det.category.lower() == "cube" and det.color.upper() == color_key:
                return det
        return None

    def encode_world_state(
        self,
        scene_observation: SceneObservation,
        robot_state: RobotState,
        previous_observation: SceneObservation | None = None,
        update_history: bool = True,
    ) -> WorldState:
        """Encode current Stage 2 perception + RobotState into ``WorldState``.

        Estimates cube linear velocity by finite difference against ``previous_observation``
        (or internal history if ``previous_observation`` is omitted). When timestamps are
        irregular/non-increasing or history is missing/occluded, safely falls back to zero
        velocity and records per-cube validity metadata.
        """
        prev = previous_observation if previous_observation is not None else self._last_observation
        t_curr = float(scene_observation.timestamp)
        dt = (t_curr - float(prev.timestamp)) if prev is not None else 0.0
        dt_valid = (
            prev is not None
            and np.isfinite(dt)
            and self.config.min_velocity_dt_s <= dt <= self.config.max_velocity_dt_s
        )

        validity: dict[str, bool] = {
            "has_previous_observation": prev is not None,
            "velocity_dt_valid": bool(dt_valid),
        }
        objects: list[WorldObjectState] = []

        for cid in CUBE_ORDER:
            curr_det = self._match_cube_detection(scene_observation, cid)
            if curr_det is None:
                validity[f"{cid}_visible"] = False
                validity[f"{cid}_velocity_estimated"] = False
                objects.append(
                    WorldObjectState(
                        object_id=cid,
                        position_world=(0.0, 0.0, 0.0),
                        linear_velocity=(0.0, 0.0, 0.0),
                        visible=False,
                        object_type="cube",
                    )
                )
                continue

            curr_pos = np.asarray(curr_det.position_world, dtype=np.float64)
            if not np.isfinite(curr_pos).all():
                raise ValueError(f"Non-finite perceived position for {cid}: {curr_det.position_world!r}")

            vel = np.zeros(3, dtype=np.float64)
            vel_ok = False
            if dt_valid and prev is not None:
                prev_det = self._match_cube_detection(prev, cid)
                if prev_det is not None:
                    prev_pos = np.asarray(prev_det.position_world, dtype=np.float64)
                    if np.isfinite(prev_pos).all():
                        raw_vel = (curr_pos - prev_pos) / dt
                        speed = float(np.linalg.norm(raw_vel))
                        if speed > self.config.max_estimated_speed_m_s and speed > 1e-9:
                            raw_vel = raw_vel * (self.config.max_estimated_speed_m_s / speed)
                        vel = raw_vel
                        vel_ok = True

            validity[f"{cid}_visible"] = True
            validity[f"{cid}_velocity_estimated"] = vel_ok
            objects.append(
                WorldObjectState(
                    object_id=cid,
                    position_world=(float(curr_pos[0]), float(curr_pos[1]), float(curr_pos[2])),
                    linear_velocity=(float(vel[0]), float(vel[1]), float(vel[2])),
                    visible=True,
                    object_type="cube",
                )
            )

        if update_history:
            self._last_observation = scene_observation

        gripper_w = float(np.sum(np.asarray(robot_state.gripper_state, dtype=np.float64)))
        return WorldState(
            timestamp=t_curr,
            objects=objects,
            robot_joint_positions=tuple(float(v) for v in robot_state.joint_positions),
            robot_joint_velocities=tuple(float(v) for v in robot_state.joint_velocities),
            end_effector_position=tuple(float(v) for v in robot_state.end_effector_position),  # type: ignore[arg-type]
            end_effector_orientation=tuple(
                tuple(float(x) for x in row) for row in robot_state.end_effector_orientation
            ),  # type: ignore[arg-type]
            gripper_width=gripper_w,
            observation_validity=validity,
            observation_source="runtime_camera",
        )


class OfflineSimulatorStateReader:
    """OFFLINE-ONLY simulator ground-truth reader for supervised dataset generation and evaluation.

    MUST NOT be called by runtime prediction (`world_model/predictor.py`) during inference.
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        kinematics: RobotKinematicsInfo | None = None,
        cube_names: tuple[str, ...] = CUBE_ORDER,
    ) -> None:
        self.model = model
        self.kinematics = kinematics or inspect_robot_kinematics(model)
        self.cube_names = cube_names
        self._cube_qpos_adr: dict[str, int] = {}
        self._cube_dof_adr: dict[str, int] = {}
        for name in cube_names:
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
            if bid < 0:
                raise LookupError(f"Cube body {name!r} missing from MuJoCo model")
            jadr = int(model.body_jntadr[bid])
            self._cube_qpos_adr[name] = int(model.jnt_qposadr[jadr])
            self._cube_dof_adr[name] = int(model.jnt_dofadr[jadr])

    def read_world_state(
        self,
        data: mujoco.MjData,
        timestamp_override: float | None = None,
    ) -> WorldState:
        """Read exact robot and cube states from MuJoCo for offline labels or evaluation."""
        rstate = read_robot_state(self.model, data, kinematics=self.kinematics)
        objects: list[WorldObjectState] = []
        validity: dict[str, bool] = {"simulator_ground_truth": True}
        for name in self.cube_names:
            qadr = self._cube_qpos_adr[name]
            dadr = self._cube_dof_adr[name]
            pos = data.qpos[qadr : qadr + 3]
            vel = data.qvel[dadr : dadr + 3]
            objects.append(
                WorldObjectState(
                    object_id=name,
                    position_world=(float(pos[0]), float(pos[1]), float(pos[2])),
                    linear_velocity=(float(vel[0]), float(vel[1]), float(vel[2])),
                    visible=True,
                    object_type="cube",
                )
            )
            validity[f"{name}_visible"] = True
            validity[f"{name}_velocity_estimated"] = False

        gripper_w = float(np.sum(np.asarray(rstate.gripper_state, dtype=np.float64)))
        ts = float(data.time) if timestamp_override is None else float(timestamp_override)
        return WorldState(
            timestamp=ts,
            objects=objects,
            robot_joint_positions=tuple(float(v) for v in rstate.joint_positions),
            robot_joint_velocities=tuple(float(v) for v in rstate.joint_velocities),
            end_effector_position=tuple(float(v) for v in rstate.end_effector_position),  # type: ignore[arg-type]
            end_effector_orientation=tuple(
                tuple(float(x) for x in row) for row in rstate.end_effector_orientation
            ),  # type: ignore[arg-type]
            gripper_width=gripper_w,
            observation_validity=validity,
            observation_source="offline_simulator",
        )


@dataclass
class StateFeatureNormalizer:
    """Zero-mean unit-variance normalizer fit on training ``WorldState`` feature vectors only."""

    mean: np.ndarray = field(default_factory=lambda: np.zeros(STATE_DIM, dtype=np.float32))
    std: np.ndarray = field(default_factory=lambda: np.ones(STATE_DIM, dtype=np.float32))
    fitted: bool = False

    def fit(self, X: np.ndarray, eps: float = 1e-4) -> StateFeatureNormalizer:
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != STATE_DIM:
            raise ValueError(f"Expected shape (N, {STATE_DIM}), got {arr.shape}")
        if not np.isfinite(arr).all():
            raise ValueError("Cannot fit StateFeatureNormalizer on non-finite values")
        self.mean = arr.mean(axis=0).astype(np.float32)
        raw_std = arr.std(axis=0)
        self.std = np.where(raw_std > eps, raw_std, 1.0).astype(np.float32)
        self.fitted = True
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float32)
        return (arr - self.mean) / self.std

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature_names": list(STATE_FEATURE_NAMES),
            "state_dim": STATE_DIM,
            "fitted": self.fitted,
            "mean": [float(v) for v in self.mean],
            "std": [float(v) for v in self.std],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> StateFeatureNormalizer:
        return cls(
            mean=np.asarray(data["mean"], dtype=np.float32),
            std=np.asarray(data["std"], dtype=np.float32),
            fitted=bool(data.get("fitted", True)),
        )


class StateFeatureEncoder:
    """Consistent ``WorldState`` -> ``(71,)`` numeric feature encoder for training and inference."""

    feature_names: tuple[str, ...] = STATE_FEATURE_NAMES
    state_dim: int = STATE_DIM

    @staticmethod
    def encode(world_state: WorldState) -> np.ndarray:
        vec = np.zeros(STATE_DIM, dtype=np.float32)
        idx = 0

        vec[idx : idx + 7] = np.asarray(world_state.robot_joint_positions, dtype=np.float32)
        idx += 7
        vec[idx : idx + 7] = np.asarray(world_state.robot_joint_velocities, dtype=np.float32)
        idx += 7
        ee_p = np.asarray(world_state.end_effector_position, dtype=np.float32)
        vec[idx : idx + 3] = ee_p
        idx += 3
        vec[idx : idx + 9] = np.asarray(world_state.end_effector_orientation, dtype=np.float32).reshape(9)
        idx += 9
        vec[idx] = float(world_state.gripper_width)
        idx += 1

        by_id = world_state.object_map()
        for cid in CUBE_ORDER:
            obj = by_id.get(cid)
            if obj is not None and obj.visible:
                vec[idx : idx + 3] = np.asarray(obj.position_world, dtype=np.float32)
                vec[idx + 3 : idx + 6] = np.asarray(obj.linear_velocity, dtype=np.float32)
                vec[idx + 6] = 1.0
            idx += 7

        for cid in CUBE_ORDER:
            obj = by_id.get(cid)
            if obj is not None and obj.visible:
                c_pos = np.asarray(obj.position_world, dtype=np.float32)
                delta = ee_p - c_pos
                dist = float(np.linalg.norm(delta))
                vec[idx : idx + 3] = delta
                vec[idx + 3] = dist
            idx += 4

        if not np.isfinite(vec).all():
            raise ValueError("Encoded state vector contains non-finite values")
        return vec

    @staticmethod
    def encode_batch(states: list[WorldState]) -> np.ndarray:
        return np.stack([StateFeatureEncoder.encode(s) for s in states], axis=0)
