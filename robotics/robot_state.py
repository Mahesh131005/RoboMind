"""Robot state inspection and forward kinematics for the Franka Panda in MuJoCo."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import mujoco
import numpy as np


ARM_JOINT_NAMES: tuple[str, ...] = (
    "joint1",
    "joint2",
    "joint3",
    "joint4",
    "joint5",
    "joint6",
    "joint7",
)
FINGER_JOINT_NAMES: tuple[str, ...] = ("finger_joint1", "finger_joint2")
ARM_ACTUATOR_NAMES: tuple[str, ...] = (
    "actuator1",
    "actuator2",
    "actuator3",
    "actuator4",
    "actuator5",
    "actuator6",
    "actuator7",
)
GRIPPER_ACTUATOR_NAME = "actuator8"
DEFAULT_BASE_BODY = "link0"
DEFAULT_EE_BODY = "hand"


class RobotStateError(RuntimeError):
    """Raised when MuJoCo robot elements are missing or kinematic state is non-finite."""


@dataclass(frozen=True)
class RobotKinematicsInfo:
    """Validated joint, actuator, limit, and body indices queried from MjModel."""

    base_body_name: str
    base_body_id: int
    end_effector_body_name: str
    end_effector_body_id: int
    arm_joint_names: tuple[str, ...]
    arm_joint_ids: tuple[int, ...]
    arm_qpos_indices: tuple[int, ...]
    arm_dof_indices: tuple[int, ...]
    arm_joint_limits: np.ndarray  # shape (7, 2)
    finger_joint_names: tuple[str, ...]
    finger_joint_ids: tuple[int, ...]
    finger_qpos_indices: tuple[int, ...]
    finger_joint_limits: np.ndarray  # shape (2, 2)
    arm_actuator_names: tuple[str, ...]
    arm_actuator_ids: tuple[int, ...]
    arm_ctrl_ranges: np.ndarray  # shape (7, 2)
    arm_actuator_gains: np.ndarray  # shape (7,)
    gripper_actuator_name: str
    gripper_actuator_id: int
    gripper_ctrl_range: tuple[float, float]


@dataclass(frozen=True)
class RobotState:
    """Snapshot of the Franka Panda kinematic and dynamic state from MuJoCo."""

    joint_positions: np.ndarray  # (7,) rad
    joint_velocities: np.ndarray  # (7,) rad/s
    end_effector_position: np.ndarray  # (3,) m in world frame
    end_effector_orientation: np.ndarray  # (3, 3) rotation matrix in world frame
    end_effector_quaternion: np.ndarray  # (4,) [w, x, y, z] in world frame
    end_effector_velocity: np.ndarray  # (6,) [vx, vy, vz, wx, wy, wz] in world frame
    gripper_state: np.ndarray  # (2,) finger slide positions in m
    simulation_time: float

    @property
    def linear_velocity(self) -> np.ndarray:
        return self.end_effector_velocity[:3]

    @property
    def angular_velocity(self) -> np.ndarray:
        return self.end_effector_velocity[3:]


def _require_id(model: mujoco.MjModel, obj_type: mujoco.mjtObj, name: str, label: str) -> int:
    obj_id = mujoco.mj_name2id(model, obj_type, name)
    if obj_id < 0:
        raise RobotStateError(f"Required {label} {name!r} not found in MuJoCo model")
    return int(obj_id)


def inspect_robot_kinematics(
    model: mujoco.MjModel,
    base_body: str = DEFAULT_BASE_BODY,
    ee_body: str = DEFAULT_EE_BODY,
) -> RobotKinematicsInfo:
    """Introspect Franka Panda joint IDs, addresses, limits, actuators, and bodies."""
    base_id = _require_id(model, mujoco.mjtObj.mjOBJ_BODY, base_body, "robot base body")
    ee_id = _require_id(model, mujoco.mjtObj.mjOBJ_BODY, ee_body, "end-effector body")

    arm_jids = tuple(
        _require_id(model, mujoco.mjtObj.mjOBJ_JOINT, name, "arm joint")
        for name in ARM_JOINT_NAMES
    )
    arm_qadr = tuple(int(model.jnt_qposadr[jid]) for jid in arm_jids)
    arm_dadr = tuple(int(model.jnt_dofadr[jid]) for jid in arm_jids)
    arm_jlim = np.array([model.jnt_range[jid] for jid in arm_jids], dtype=np.float64)

    finger_jids = tuple(
        _require_id(model, mujoco.mjtObj.mjOBJ_JOINT, name, "finger joint")
        for name in FINGER_JOINT_NAMES
    )
    finger_qadr = tuple(int(model.jnt_qposadr[jid]) for jid in finger_jids)
    finger_jlim = np.array([model.jnt_range[jid] for jid in finger_jids], dtype=np.float64)

    arm_aids = tuple(
        _require_id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name, "arm actuator")
        for name in ARM_ACTUATOR_NAMES
    )
    # Verify each arm actuator drives the matching named arm joint.
    for aid, expected_jid, aname in zip(arm_aids, arm_jids, ARM_ACTUATOR_NAMES):
        if int(model.actuator_trntype[aid]) != int(mujoco.mjtTrn.mjTRN_JOINT):
            raise RobotStateError(f"Actuator {aname!r} is not a joint transmission actuator")
        if int(model.actuator_trnid[aid, 0]) != expected_jid:
            raise RobotStateError(f"Actuator {aname!r} does not target expected joint ID {expected_jid}")

    arm_crange = np.array([model.actuator_ctrlrange[aid] for aid in arm_aids], dtype=np.float64)
    arm_gains = np.array([float(model.actuator_gainprm[aid, 0]) for aid in arm_aids], dtype=np.float64)

    grip_aid = _require_id(
        model, mujoco.mjtObj.mjOBJ_ACTUATOR, GRIPPER_ACTUATOR_NAME, "gripper actuator"
    )
    grip_crange = (
        float(model.actuator_ctrlrange[grip_aid, 0]),
        float(model.actuator_ctrlrange[grip_aid, 1]),
    )

    return RobotKinematicsInfo(
        base_body_name=base_body,
        base_body_id=base_id,
        end_effector_body_name=ee_body,
        end_effector_body_id=ee_id,
        arm_joint_names=ARM_JOINT_NAMES,
        arm_joint_ids=arm_jids,
        arm_qpos_indices=arm_qadr,
        arm_dof_indices=arm_dadr,
        arm_joint_limits=arm_jlim,
        finger_joint_names=FINGER_JOINT_NAMES,
        finger_joint_ids=finger_jids,
        finger_qpos_indices=finger_qadr,
        finger_joint_limits=finger_jlim,
        arm_actuator_names=ARM_ACTUATOR_NAMES,
        arm_actuator_ids=arm_aids,
        arm_ctrl_ranges=arm_crange,
        arm_actuator_gains=arm_gains,
        gripper_actuator_name=GRIPPER_ACTUATOR_NAME,
        gripper_actuator_id=grip_aid,
        gripper_ctrl_range=grip_crange,
    )


def _validate_finite_array(arr: np.ndarray, label: str) -> np.ndarray:
    if not np.isfinite(arr).all():
        raise RobotStateError(f"Non-finite values detected in {label}: {arr!r}")
    return arr


def read_robot_state(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    kinematics: RobotKinematicsInfo | None = None,
) -> RobotState:
    """Read current robot state and end-effector kinematics directly from MuJoCo."""
    kin = kinematics or inspect_robot_kinematics(model)
    mujoco.mj_forward(model, data)

    qpos = _validate_finite_array(
        np.array([data.qpos[i] for i in kin.arm_qpos_indices], dtype=np.float64),
        "joint_positions",
    )
    qvel = _validate_finite_array(
        np.array([data.qvel[i] for i in kin.arm_dof_indices], dtype=np.float64),
        "joint_velocities",
    )
    ee_pos = _validate_finite_array(
        data.xpos[kin.end_effector_body_id].copy().astype(np.float64),
        "end_effector_position",
    )
    ee_mat = _validate_finite_array(
        data.xmat[kin.end_effector_body_id].reshape(3, 3).copy().astype(np.float64),
        "end_effector_orientation",
    )
    ee_quat = _validate_finite_array(
        data.xquat[kin.end_effector_body_id].copy().astype(np.float64),
        "end_effector_quaternion",
    )

    # mj_objectVelocity outputs [angular(3), linear(3)] in world frame when flg_local=0.
    raw_vel = np.zeros(6, dtype=np.float64)
    mujoco.mj_objectVelocity(
        model, data, mujoco.mjtObj.mjOBJ_BODY, kin.end_effector_body_id, raw_vel, 0
    )
    ee_vel = _validate_finite_array(
        np.concatenate([raw_vel[3:6], raw_vel[0:3]]).astype(np.float64),
        "end_effector_velocity",
    )

    gripper = _validate_finite_array(
        np.array([data.qpos[i] for i in kin.finger_qpos_indices], dtype=np.float64),
        "gripper_state",
    )

    return RobotState(
        joint_positions=qpos,
        joint_velocities=qvel,
        end_effector_position=ee_pos,
        end_effector_orientation=ee_mat,
        end_effector_quaternion=ee_quat,
        end_effector_velocity=ee_vel,
        gripper_state=gripper,
        simulation_time=float(data.time),
    )


def get_end_effector_pose(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    kinematics: RobotKinematicsInfo | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return current end-effector ``(position_3d, rotation_matrix_3x3)``."""
    state = read_robot_state(model, data, kinematics=kinematics)
    return state.end_effector_position, state.end_effector_orientation


def forward_kinematics(
    model: mujoco.MjModel,
    joint_positions: Sequence[float] | np.ndarray,
    kinematics: RobotKinematicsInfo | None = None,
    scratch_data: mujoco.MjData | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute forward kinematics in an isolated MjData without mutating live simulation."""
    kin = kinematics or inspect_robot_kinematics(model)
    q = np.asarray(joint_positions, dtype=np.float64)
    if q.shape != (len(kin.arm_qpos_indices),):
        raise ValueError(f"Expected {len(kin.arm_qpos_indices)} joint angles, got {q.shape}")
    _validate_finite_array(q, "joint_positions")

    work_data = scratch_data if scratch_data is not None else mujoco.MjData(model)
    for idx, val in zip(kin.arm_qpos_indices, q):
        work_data.qpos[idx] = float(val)

    mujoco.mj_kinematics(model, work_data)
    pos = _validate_finite_array(
        work_data.xpos[kin.end_effector_body_id].copy().astype(np.float64),
        "fk_position",
    )
    mat = _validate_finite_array(
        work_data.xmat[kin.end_effector_body_id].reshape(3, 3).copy().astype(np.float64),
        "fk_orientation",
    )
    quat = _validate_finite_array(
        work_data.xquat[kin.end_effector_body_id].copy().astype(np.float64),
        "fk_quaternion",
    )
    return pos, mat, quat
