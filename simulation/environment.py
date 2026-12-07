"""Simulation environment representation, named object lookups, and state management."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from configs import RoboMindConfig
from simulation.model_loader import (
    LoadedSimulation,
    RobotMetadata,
    initialize_robot_at_home,
    load_simulation,
)

logger = logging.getLogger("robomind.simulation.environment")

DEFAULT_CUBE_NAMES: tuple[str, ...] = (
    "cube_red",
    "cube_blue",
    "cube_green",
    "cube_yellow",
)
DEFAULT_CONTAINER_NAME = "container"
DEFAULT_TABLE_NAME = "table"
DEFAULT_OVERVIEW_CAMERA = "overview"


class ObjectNotFoundError(LookupError):
    """Raised when a named body, joint, geom, or camera is missing from the scene."""


@dataclass(frozen=True)
class ObjectState:
    """Pose and velocity snapshot of a named body in the simulation."""

    name: str
    body_id: int
    position: np.ndarray
    quaternion: np.ndarray
    linear_velocity: np.ndarray
    is_dynamic: bool


@dataclass(frozen=True)
class SimulationState:
    """Snapshot of the full robot and scene object state at a point in simulation time."""

    time: float
    step_count: int
    arm_qpos: np.ndarray
    finger_qpos: np.ndarray
    ctrl: np.ndarray
    hand_position: np.ndarray
    cubes: dict[str, ObjectState]
    container: ObjectState
    is_finite: bool


class RoboMindEnvironment:
    """High-level interface to the RoboMind MuJoCo tabletop environment."""

    def __init__(
        self,
        loaded: LoadedSimulation | None = None,
        scene_path: Path | str | None = None,
        config: RoboMindConfig | None = None,
        cube_names: tuple[str, ...] = DEFAULT_CUBE_NAMES,
        container_name: str = DEFAULT_CONTAINER_NAME,
    ) -> None:
        self._loaded = loaded or load_simulation(scene_path=scene_path, config=config)
        self.model: mujoco.MjModel = self._loaded.model
        self.data: mujoco.MjData = self._loaded.data
        self.scene_path: Path = self._loaded.scene_path
        self.robot: RobotMetadata = self._loaded.robot

        self.cube_names: tuple[str, ...] = cube_names
        self.container_name: str = container_name
        self.step_count: int = 0

        self._cube_body_ids: dict[str, int] = {
            name: self._lookup_id(mujoco.mjtObj.mjOBJ_BODY, name, "cube body")
            for name in self.cube_names
        }
        self._cube_qpos_adr: dict[str, int] = self._resolve_freejoint_qpos_indices()
        self._container_body_id: int = self._lookup_id(
            mujoco.mjtObj.mjOBJ_BODY, self.container_name, "container body"
        )
        self._table_body_id: int = self._lookup_id(
            mujoco.mjtObj.mjOBJ_BODY, DEFAULT_TABLE_NAME, "table body"
        )
        self._table_top_geom_id: int = self._lookup_id(
            mujoco.mjtObj.mjOBJ_GEOM, "table_top", "table_top geom"
        )
        self._hand_body_id: int = self._lookup_id(
            mujoco.mjtObj.mjOBJ_BODY, "hand", "robot hand body"
        )
        self._overview_camera_id: int = self._lookup_id(
            mujoco.mjtObj.mjOBJ_CAMERA, DEFAULT_OVERVIEW_CAMERA, "overview camera"
        )

    def _lookup_id(self, obj_type: mujoco.mjtObj, name: str, label: str) -> int:
        obj_id = mujoco.mj_name2id(self.model, obj_type, name)
        if obj_id < 0:
            raise ObjectNotFoundError(f"Expected {label} {name!r} not found in scene")
        return int(obj_id)

    def _resolve_freejoint_qpos_indices(self) -> dict[str, int]:
        indices: dict[str, int] = {}
        for name, body_id in self._cube_body_ids.items():
            jnt_num = int(self.model.body_jntnum[body_id])
            jnt_adr = int(self.model.body_jntadr[body_id])
            if jnt_num != 1 or self.model.jnt_type[jnt_adr] != mujoco.mjtJoint.mjJNT_FREE:
                raise ObjectNotFoundError(
                    f"Cube {name!r} must have exactly one freejoint for 6-DoF motion"
                )
            indices[name] = int(self.model.jnt_qposadr[jnt_adr])
        return indices

    def get_cube_names(self) -> tuple[str, ...]:
        """Return the tuple of cube body names tracked by this environment."""
        return self.cube_names

    def get_camera_id(self, camera_name: str = DEFAULT_OVERVIEW_CAMERA) -> int:
        """Return the MuJoCo camera ID for ``camera_name``."""
        if camera_name == DEFAULT_OVERVIEW_CAMERA:
            return self._overview_camera_id
        return self._lookup_id(mujoco.mjtObj.mjOBJ_CAMERA, camera_name, "camera")

    def get_table_top_z(self) -> float:
        """Return the world z-coordinate of the manipulation table top surface."""
        top_center_z = float(self.data.geom_xpos[self._table_top_geom_id, 2])
        half_thickness = float(self.model.geom_size[self._table_top_geom_id, 2])
        return top_center_z + half_thickness

    def get_cube_state(self, cube_name: str) -> ObjectState:
        """Return the current pose and velocity of a named cube."""
        if cube_name not in self._cube_body_ids:
            raise ObjectNotFoundError(f"Unknown cube name: {cube_name!r}")
        body_id = self._cube_body_ids[cube_name]
        qadr = self._cube_qpos_adr[cube_name]
        jnt_adr = int(self.model.body_jntadr[body_id])
        dof_adr = int(self.model.jnt_dofadr[jnt_adr])
        return ObjectState(
            name=cube_name,
            body_id=body_id,
            position=self.data.qpos[qadr : qadr + 3].copy(),
            quaternion=self.data.qpos[qadr + 3 : qadr + 7].copy(),
            linear_velocity=self.data.qvel[dof_adr : dof_adr + 3].copy(),
            is_dynamic=True,
        )

    def get_all_cube_states(self) -> dict[str, ObjectState]:
        """Return current states for all tracked cubes keyed by body name."""
        return {name: self.get_cube_state(name) for name in self.cube_names}

    def get_container_state(self) -> ObjectState:
        """Return the current pose of the static container."""
        return ObjectState(
            name=self.container_name,
            body_id=self._container_body_id,
            position=self.data.xpos[self._container_body_id].copy(),
            quaternion=self.data.xquat[self._container_body_id].copy(),
            linear_velocity=np.zeros(3, dtype=np.float64),
            is_dynamic=False,
        )

    def get_end_effector_position(self) -> np.ndarray:
        """Return the world-frame (x, y, z) position of the Panda hand body."""
        return self.data.xpos[self._hand_body_id].copy()

    def get_arm_qpos(self) -> np.ndarray:
        """Return the 7 arm joint positions in radians."""
        return np.array([self.data.qpos[idx] for idx in self.robot.arm_qpos_indices], dtype=np.float64)

    def get_finger_qpos(self) -> np.ndarray:
        """Return the 2 gripper finger slide positions in meters."""
        return np.array(
            [self.data.qpos[idx] for idx in self.robot.finger_qpos_indices], dtype=np.float64
        )

    def set_cube_pose(
        self,
        cube_name: str,
        position: tuple[float, float, float] | np.ndarray,
        quaternion: tuple[float, float, float, float] | np.ndarray | None = None,
    ) -> None:
        """Place a dynamic cube at a given world position/orientation and zero its velocity."""
        if cube_name not in self._cube_qpos_adr:
            raise ObjectNotFoundError(f"Unknown cube name: {cube_name!r}")

        pos = np.asarray(position, dtype=np.float64)
        if pos.shape != (3,):
            raise ValueError(f"Position must have shape (3,), got {pos.shape}")

        quat = (
            np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
            if quaternion is None
            else np.asarray(quaternion, dtype=np.float64)
        )
        if quat.shape != (4,):
            raise ValueError(f"Quaternion must have shape (4,), got {quat.shape}")

        qadr = self._cube_qpos_adr[cube_name]
        self.data.qpos[qadr : qadr + 3] = pos
        self.data.qpos[qadr + 3 : qadr + 7] = quat

        body_id = self._cube_body_ids[cube_name]
        jnt_adr = int(self.model.body_jntadr[body_id])
        dof_adr = int(self.model.jnt_dofadr[jnt_adr])
        self.data.qvel[dof_adr : dof_adr + 6] = 0.0
        mujoco.mj_forward(self.model, self.data)

    def get_state(self) -> SimulationState:
        """Capture a complete state snapshot of the robot, cubes, and container."""
        is_finite = bool(
            np.isfinite(self.data.qpos).all()
            and np.isfinite(self.data.qvel).all()
            and np.isfinite(self.data.ctrl).all()
        )
        return SimulationState(
            time=float(self.data.time),
            step_count=self.step_count,
            arm_qpos=self.get_arm_qpos(),
            finger_qpos=self.get_finger_qpos(),
            ctrl=self.data.ctrl.copy(),
            hand_position=self.get_end_effector_position(),
            cubes=self.get_all_cube_states(),
            container=self.get_container_state(),
            is_finite=is_finite,
        )

    def reset(self, warmup_steps: int = 0) -> SimulationState:
        """Reset simulation time, robot pose, and objects to the home keyframe."""
        initialize_robot_at_home(
            self.model,
            self.data,
            keyframe_name="home",
            warmup_steps=warmup_steps,
        )
        self.step_count = 0
        logger.info("Environment reset to keyframe 'home'")
        return self.get_state()
