"""Independent Franka Panda gripper controller (actuator8) with contact verification."""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from configs import PathConfig
from robotics.robot_state import RobotKinematicsInfo, inspect_robot_kinematics

logger = logging.getLogger("robomind.robotics.gripper")


@dataclass(frozen=True)
class GripperConfig:
    """Calibrated gripper stroke, tolerance, and contact parameters."""

    open_width_m: float = 0.080
    closed_width_m: float = 0.000
    max_opening_m: float = 0.080
    min_opening_m: float = 0.000
    width_tolerance_m: float = 0.004
    finger_sync_tolerance_m: float = 0.002
    timeout_s: float = 0.8
    settle_steps: int = 200
    min_cube_hold_width_m: float = 0.015
    require_both_fingers_contact: bool = True

    @classmethod
    def from_json(cls, config_path: Path | str | None = None) -> GripperConfig:
        target = (
            Path(config_path)
            if config_path is not None
            else PathConfig().configs_dir / "robotics_config.json"
        )
        if not target.is_file():
            return cls()
        payload: dict[str, Any] = json.loads(target.read_text(encoding="utf-8"))
        g = payload.get("gripper", {})
        return cls(
            open_width_m=float(g.get("open_width_m", 0.080)),
            closed_width_m=float(g.get("closed_width_m", 0.000)),
            max_opening_m=float(g.get("max_opening_m", 0.080)),
            min_opening_m=float(g.get("min_opening_m", 0.000)),
            width_tolerance_m=float(g.get("width_tolerance_m", 0.004)),
            finger_sync_tolerance_m=float(g.get("finger_sync_tolerance_m", 0.002)),
            timeout_s=float(g.get("timeout_s", 0.8)),
            settle_steps=int(g.get("settle_steps", 200)),
            min_cube_hold_width_m=float(g.get("min_cube_hold_width_m", 0.015)),
            require_both_fingers_contact=bool(g.get("require_both_fingers_contact", True)),
        )


@dataclass(frozen=True)
class GripperState:
    """Snapshot of the Franka Panda parallel-jaw gripper state."""

    finger_positions_m: tuple[float, float]
    opening_width_m: float
    finger_velocities_m_s: tuple[float, float]
    ctrl_command: float
    is_synchronized: bool
    is_open: bool
    is_closed: bool


@dataclass(frozen=True)
class GripperCommandResult:
    """Structured result of a gripper actuation command."""

    success: bool
    state: GripperState
    steps_executed: int
    duration_s: float
    timed_out: bool
    contact_detected: bool
    reason: str
    warnings: list[str] = field(default_factory=list)


class GripperController:
    """Controls Panda actuator8 independently of the 7 arm position actuators."""

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        kinematics: RobotKinematicsInfo | None = None,
        config: GripperConfig | None = None,
    ) -> None:
        self.model = model
        self.data = data
        self.kinematics = kinematics or inspect_robot_kinematics(model)
        self.config = config or GripperConfig.from_json()
        self._finger_dof_indices = tuple(
            int(model.jnt_dofadr[jid]) for jid in self.kinematics.finger_joint_ids
        )

    def width_to_ctrl(self, width_m: float) -> float:
        """Convert desired total opening width (m) to actuator8 ctrl [0, 255]."""
        if not math.isfinite(width_m):
            raise ValueError(f"Gripper width must be finite, got {width_m!r}")
        c_low, c_high = self.kinematics.gripper_ctrl_range
        clamped_w = float(np.clip(width_m, self.config.min_opening_m, self.config.max_opening_m))
        ratio = (clamped_w - self.config.min_opening_m) / max(
            1e-9, self.config.max_opening_m - self.config.min_opening_m
        )
        ctrl = c_low + ratio * (c_high - c_low)
        return float(np.clip(ctrl, c_low, c_high))

    def read_gripper_state(self) -> GripperState:
        """Read current finger positions, total opening width, velocities, and synchronization."""
        f1 = float(self.data.qpos[self.kinematics.finger_qpos_indices[0]])
        f2 = float(self.data.qpos[self.kinematics.finger_qpos_indices[1]])
        v1 = float(self.data.qvel[self._finger_dof_indices[0]])
        v2 = float(self.data.qvel[self._finger_dof_indices[1]])
        width = f1 + f2
        ctrl_cmd = float(self.data.ctrl[self.kinematics.gripper_actuator_id])
        synced = abs(f1 - f2) <= self.config.finger_sync_tolerance_m
        is_open = width >= (self.config.open_width_m - self.config.width_tolerance_m)
        is_closed = width <= (self.config.closed_width_m + self.config.width_tolerance_m)
        return GripperState(
            finger_positions_m=(f1, f2),
            opening_width_m=width,
            finger_velocities_m_s=(v1, v2),
            ctrl_command=ctrl_cmd,
            is_synchronized=synced,
            is_open=is_open,
            is_closed=is_closed,
        )

    def verify_grasp_contact(
        self,
        target_body_name: str | None = None,
    ) -> tuple[bool, dict[str, int]]:
        """Verify finger-to-object contact via MuJoCo active contacts.

        Returns ``(grasp_ok, contact_counts_by_side)`` where ``grasp_ok`` requires
        contact on left/right fingers (against ``target_body_name`` if specified) and
        non-zero object width between the fingers.
        """
        left_contacts = 0
        right_contacts = 0
        for i in range(int(self.data.ncon)):
            c = self.data.contact[i]
            if float(c.dist) > 0.001:
                continue
            b1 = mujoco.mj_id2name(
                self.model, mujoco.mjtObj.mjOBJ_BODY, int(self.model.geom_bodyid[int(c.geom1)])
            ) or ""
            b2 = mujoco.mj_id2name(
                self.model, mujoco.mjtObj.mjOBJ_BODY, int(self.model.geom_bodyid[int(c.geom2)])
            ) or ""

            if target_body_name is not None:
                pair = {b1, b2}
                if target_body_name not in pair:
                    continue
                other = b1 if b2 == target_body_name else b2
            else:
                if b1 in {"left_finger", "right_finger"} and not b2.startswith(("left_finger", "right_finger", "hand")):
                    other = b1
                elif b2 in {"left_finger", "right_finger"} and not b1.startswith(("left_finger", "right_finger", "hand")):
                    other = b2
                else:
                    continue

            if other == "left_finger":
                left_contacts += 1
            elif other == "right_finger":
                right_contacts += 1

        state = self.read_gripper_state()
        width_ok = state.opening_width_m >= self.config.min_cube_hold_width_m
        if self.config.require_both_fingers_contact:
            contact_ok = left_contacts > 0 and right_contacts > 0 and width_ok
        else:
            contact_ok = (left_contacts > 0 or right_contacts > 0) and width_ok

        return contact_ok, {"left_finger": left_contacts, "right_finger": right_contacts}

    def _apply_arm_gravity_hold(self, hold_arm_qpos: np.ndarray | None) -> None:
        """Keep arm actuators holding ``hold_arm_qpos`` if provided, without changing target."""
        if hold_arm_qpos is None:
            return
        gains = self.kinematics.arm_actuator_gains
        bias = np.array(
            [float(self.data.qfrc_bias[idx]) for idx in self.kinematics.arm_dof_indices],
            dtype=np.float64,
        )
        safe_gains = np.where(np.abs(gains) > 1e-6, gains, 1.0)
        compensated = hold_arm_qpos + (bias / safe_gains)
        low = self.kinematics.arm_ctrl_ranges[:, 0]
        high = self.kinematics.arm_ctrl_ranges[:, 1]
        clipped = np.clip(compensated, low, high)
        for aid, val in zip(self.kinematics.arm_actuator_ids, clipped):
            self.data.ctrl[aid] = float(val)

    def set_gripper_width(
        self,
        width_m: float,
        wait: bool = True,
        timeout_s: float | None = None,
        step_callback: Any | None = None,
        hold_current_arm: bool = True,
    ) -> GripperCommandResult:
        """Command actuator8 to ``width_m`` without overwriting arm actuator targets."""
        if not math.isfinite(width_m):
            raise ValueError(f"width_m must be finite, got {width_m!r}")
        if width_m < self.config.min_opening_m - 1e-6 or width_m > self.config.max_opening_m + 1e-6:
            raise ValueError(
                f"Requested gripper width {width_m:.4f} m outside physical range "
                f"[{self.config.min_opening_m:.4f}, {self.config.max_opening_m:.4f}] m."
            )

        ctrl_val = self.width_to_ctrl(width_m)
        self.data.ctrl[self.kinematics.gripper_actuator_id] = ctrl_val

        if not wait:
            st = self.read_gripper_state()
            return GripperCommandResult(
                success=True,
                state=st,
                steps_executed=0,
                duration_s=0.0,
                timed_out=False,
                contact_detected=False,
                reason="Gripper command dispatched asynchronously.",
            )

        dt = float(self.model.opt.timestep)
        max_steps = max(1, int(round((timeout_s or self.config.timeout_s) / dt)))
        hold_q = (
            np.array([self.data.qpos[i] for i in self.kinematics.arm_qpos_indices], dtype=np.float64)
            if hold_current_arm
            else None
        )

        steps_done = 0
        for step_idx in range(max_steps):
            self._apply_arm_gravity_hold(hold_q)
            self.data.ctrl[self.kinematics.gripper_actuator_id] = ctrl_val
            mujoco.mj_step(self.model, self.data)
            steps_done += 1

            if step_callback is not None:
                step_callback(step_idx, self.data)

            st = self.read_gripper_state()
            if (
                step_idx >= 30
                and abs(st.opening_width_m - width_m) <= self.config.width_tolerance_m
                and max(abs(st.finger_velocities_m_s[0]), abs(st.finger_velocities_m_s[1])) < 0.005
            ):
                return GripperCommandResult(
                    success=True,
                    state=st,
                    steps_executed=steps_done,
                    duration_s=steps_done * dt,
                    timed_out=False,
                    contact_detected=False,
                    reason=f"Gripper reached {st.opening_width_m:.4f} m within tolerance.",
                )

        st = self.read_gripper_state()
        return GripperCommandResult(
            success=False,
            state=st,
            steps_executed=steps_done,
            duration_s=steps_done * dt,
            timed_out=True,
            contact_detected=False,
            reason=f"Gripper timed out reaching {width_m:.4f} m (actual={st.opening_width_m:.4f} m).",
        )

    def open_gripper(
        self,
        wait: bool = True,
        step_callback: Any | None = None,
    ) -> GripperCommandResult:
        """Open gripper to configured open width (0.080 m)."""
        return self.set_gripper_width(
            self.config.open_width_m,
            wait=wait,
            step_callback=step_callback,
        )

    def close_gripper(
        self,
        wait: bool = True,
        require_contact: bool = False,
        target_body_name: str | None = None,
        timeout_s: float | None = None,
        step_callback: Any | None = None,
        hold_current_arm: bool = True,
    ) -> GripperCommandResult:
        """Close gripper via actuator8, optionally stalling on object contact."""
        ctrl_val = self.width_to_ctrl(self.config.closed_width_m)
        self.data.ctrl[self.kinematics.gripper_actuator_id] = ctrl_val

        if not wait:
            st = self.read_gripper_state()
            return GripperCommandResult(
                success=True,
                state=st,
                steps_executed=0,
                duration_s=0.0,
                timed_out=False,
                contact_detected=False,
                reason="Gripper close command dispatched asynchronously.",
            )

        dt = float(self.model.opt.timestep)
        max_steps = max(1, int(round((timeout_s or self.config.timeout_s) / dt)))
        hold_q = (
            np.array([self.data.qpos[i] for i in self.kinematics.arm_qpos_indices], dtype=np.float64)
            if hold_current_arm
            else None
        )

        steps_done = 0
        for step_idx in range(max_steps):
            self._apply_arm_gravity_hold(hold_q)
            self.data.ctrl[self.kinematics.gripper_actuator_id] = ctrl_val
            mujoco.mj_step(self.model, self.data)
            steps_done += 1

            if step_callback is not None:
                step_callback(step_idx, self.data)

            st = self.read_gripper_state()
            settled = (
                step_idx >= self.config.settle_steps // 2
                and max(abs(st.finger_velocities_m_s[0]), abs(st.finger_velocities_m_s[1])) < 0.002
            )
            if not settled:
                continue

            has_contact, counts = self.verify_grasp_contact(target_body_name=target_body_name)
            if require_contact:
                if has_contact:
                    return GripperCommandResult(
                        success=True,
                        state=st,
                        steps_executed=steps_done,
                        duration_s=steps_done * dt,
                        timed_out=False,
                        contact_detected=True,
                        reason=(
                            f"Grasp contact verified on {target_body_name or 'object'} "
                            f"(left={counts['left_finger']}, right={counts['right_finger']}, "
                            f"width={st.opening_width_m:.4f} m)."
                        ),
                    )
                if st.is_closed:
                    return GripperCommandResult(
                        success=False,
                        state=st,
                        steps_executed=steps_done,
                        duration_s=steps_done * dt,
                        timed_out=False,
                        contact_detected=False,
                        reason="Gripper closed fully without grasping an object.",
                    )
            elif st.is_closed or has_contact:
                return GripperCommandResult(
                    success=True,
                    state=st,
                    steps_executed=steps_done,
                    duration_s=steps_done * dt,
                    timed_out=False,
                    contact_detected=has_contact,
                    reason=f"Gripper closed cleanly (width={st.opening_width_m:.4f} m).",
                )

        st = self.read_gripper_state()
        has_contact, counts = self.verify_grasp_contact(target_body_name=target_body_name)
        if require_contact and not has_contact:
            return GripperCommandResult(
                success=False,
                state=st,
                steps_executed=steps_done,
                duration_s=steps_done * dt,
                timed_out=True,
                contact_detected=False,
                reason=f"Timed out waiting for grasp contact (width={st.opening_width_m:.4f} m, counts={counts}).",
            )
        return GripperCommandResult(
            success=not require_contact or has_contact,
            state=st,
            steps_executed=steps_done,
            duration_s=steps_done * dt,
            timed_out=True,
            contact_detected=has_contact,
            reason=f"Gripper close finished at timeout (width={st.opening_width_m:.4f} m).",
        )
