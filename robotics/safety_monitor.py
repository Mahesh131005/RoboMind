"""MuJoCo contact inspection and pre-/in-flight safety monitoring for Stage 5A."""

from __future__ import annotations

from dataclasses import dataclass, field

import mujoco
import numpy as np

from robotics.robot_state import RobotKinematicsInfo, inspect_robot_kinematics
from robotics.trajectory import JointTrajectory


ROBOT_MOVING_BODIES: frozenset[str] = frozenset(
    {
        "link1",
        "link2",
        "link3",
        "link4",
        "link5",
        "link6",
        "link7",
        "hand",
        "left_finger",
        "right_finger",
    }
)
ROBOT_FINGER_BODIES: frozenset[str] = frozenset({"left_finger", "right_finger"})
ROBOT_BASE_BODY = "link0"


@dataclass(frozen=True)
class TaskContactPolicy:
    """Task-scoped contact permissions active during manipulation."""

    active_target_body: str | None = None
    allow_finger_target_contact: bool = False
    require_grasp_maintained: bool = False


@dataclass(frozen=True)
class ContactEvent:
    """Classified MuJoCo contact pair observed during execution."""

    geom1: str
    geom2: str
    body1: str
    body2: str
    dist: float
    category: str  # ALLOWED, ALLOWED_GRASP, ROBOT_TABLE, ROBOT_ENV, ROBOT_CUBE, SELF_COLLISION
    is_unexpected: bool


@dataclass(frozen=True)
class SafetyCheckResult:
    """Result of pre-execution or runtime safety monitoring."""

    safe: bool
    reason: str | None = None
    contacts: list[ContactEvent] = field(default_factory=list)


class SafetyMonitor:
    """Classifies MuJoCo contacts and enforces pre-flight/runtime safety constraints."""

    def __init__(
        self,
        model: mujoco.MjModel,
        kinematics: RobotKinematicsInfo | None = None,
        contact_dist_threshold: float = 0.001,
        workspace_x: tuple[float, float] = (-0.25, 1.05),
        workspace_y: tuple[float, float] = (-0.65, 0.65),
        min_ee_z: float = 0.05,
        max_ee_z: float = 1.25,
        contact_policy: TaskContactPolicy | None = None,
    ) -> None:
        self.model = model
        self.kinematics = kinematics or inspect_robot_kinematics(model)
        self.contact_dist_threshold = float(contact_dist_threshold)
        self.workspace_x = workspace_x
        self.workspace_y = workspace_y
        self.min_ee_z = float(min_ee_z)
        self.max_ee_z = float(max_ee_z)
        self.contact_policy: TaskContactPolicy = contact_policy or TaskContactPolicy()

    def set_contact_policy(self, policy: TaskContactPolicy) -> None:
        """Activate a task-scoped contact policy for manipulation."""
        self.contact_policy = policy

    def clear_contact_policy(self) -> None:
        """Revert to strict Stage 5A policy (no robot-object contacts permitted)."""
        self.contact_policy = TaskContactPolicy()

    def _geom_name(self, geom_id: int) -> str:
        name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, geom_id)
        return name if name is not None else f"geom_{geom_id}"

    def _body_name_of_geom(self, geom_id: int) -> str:
        body_id = int(self.model.geom_bodyid[geom_id])
        name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, body_id)
        return name if name is not None else f"body_{body_id}"

    def classify_contact(self, body1: str, body2: str, geom1: str, geom2: str, dist: float) -> ContactEvent:
        """Classify a contact pair as ALLOWED/ALLOWED_GRASP or an unexpected robot collision."""
        b1_moving = body1 in ROBOT_MOVING_BODIES
        b2_moving = body2 in ROBOT_MOVING_BODIES
        b1_robot = b1_moving or body1 == ROBOT_BASE_BODY
        b2_robot = b2_moving or body2 == ROBOT_BASE_BODY

        # Non-robot physics contacts (cubes on table, cubes in container, cubes touching each other) are allowed.
        if not b1_robot and not b2_robot:
            return ContactEvent(geom1, geom2, body1, body2, dist, "ALLOWED", False)

        # Static base resting on table/world is expected.
        if {body1, body2} == {ROBOT_BASE_BODY, "table"} or {body1, body2} == {ROBOT_BASE_BODY, "world"}:
            return ContactEvent(geom1, geom2, body1, body2, dist, "ALLOWED", False)

        # Two robot bodies touching unexpectedly.
        if b1_robot and b2_robot:
            return ContactEvent(geom1, geom2, body1, body2, dist, "SELF_COLLISION", True)

        robot_body = body1 if b1_robot else body2
        other = body2 if b1_robot else body1

        # Task-scoped grasp permission: ONLY left/right fingers against active_target_body.
        if (
            self.contact_policy.allow_finger_target_contact
            and self.contact_policy.active_target_body is not None
            and robot_body in ROBOT_FINGER_BODIES
            and other == self.contact_policy.active_target_body
        ):
            return ContactEvent(geom1, geom2, body1, body2, dist, "ALLOWED_GRASP", False)

        if other.startswith("cube_"):
            return ContactEvent(geom1, geom2, body1, body2, dist, "ROBOT_CUBE", True)
        if other == "table":
            return ContactEvent(geom1, geom2, body1, body2, dist, "ROBOT_TABLE", True)
        return ContactEvent(geom1, geom2, body1, body2, dist, "ROBOT_ENV", True)

    def check_contacts(self, data: mujoco.MjData) -> SafetyCheckResult:
        """Inspect active MuJoCo contacts and flag unexpected collisions or dropped objects."""
        events: list[ContactEvent] = []
        unexpected: list[ContactEvent] = []
        target_grasp_contacts = 0

        for i in range(int(data.ncon)):
            c = data.contact[i]
            if float(c.dist) > self.contact_dist_threshold:
                continue
            g1 = self._geom_name(int(c.geom1))
            g2 = self._geom_name(int(c.geom2))
            b1 = self._body_name_of_geom(int(c.geom1))
            b2 = self._body_name_of_geom(int(c.geom2))
            ev = self.classify_contact(b1, b2, g1, g2, float(c.dist))
            events.append(ev)
            if ev.category == "ALLOWED_GRASP":
                target_grasp_contacts += 1
            if ev.is_unexpected:
                unexpected.append(ev)

        if unexpected:
            first = unexpected[0]
            reason = (
                f"Unexpected {first.category} collision between "
                f"{first.body1} ({first.geom1}) and {first.body2} ({first.geom2}) "
                f"(dist={first.dist:.5f} m)."
            )
            return SafetyCheckResult(safe=False, reason=reason, contacts=events)

        if (
            self.contact_policy.require_grasp_maintained
            and self.contact_policy.active_target_body is not None
            and target_grasp_contacts == 0
        ):
            return SafetyCheckResult(
                safe=False,
                reason=(
                    f"Held object {self.contact_policy.active_target_body!r} lost finger grasp "
                    "contact (dropped during transport)."
                ),
                contacts=events,
            )

        return SafetyCheckResult(safe=True, reason=None, contacts=events)

    def validate_target_workspace(self, target_pos: np.ndarray) -> SafetyCheckResult:
        """Check whether a requested 3D end-effector target lies within safe bounds."""
        p = np.asarray(target_pos, dtype=np.float64)
        if p.shape != (3,) or not np.isfinite(p).all():
            return SafetyCheckResult(safe=False, reason=f"Non-finite or invalid target position: {target_pos!r}")

        x, y, z = float(p[0]), float(p[1]), float(p[2])
        if not (self.workspace_x[0] <= x <= self.workspace_x[1]):
            return SafetyCheckResult(
                safe=False,
                reason=f"Target x={x:.3f} m outside safe workspace [{self.workspace_x[0]}, {self.workspace_x[1]}].",
            )
        if not (self.workspace_y[0] <= y <= self.workspace_y[1]):
            return SafetyCheckResult(
                safe=False,
                reason=f"Target y={y:.3f} m outside safe workspace [{self.workspace_y[0]}, {self.workspace_y[1]}].",
            )
        if not (self.min_ee_z <= z <= self.max_ee_z):
            return SafetyCheckResult(
                safe=False,
                reason=f"Target z={z:.3f} m outside safe end-effector range [{self.min_ee_z}, {self.max_ee_z}].",
            )
        return SafetyCheckResult(safe=True)

    def validate_pre_execution(self, trajectory: JointTrajectory) -> SafetyCheckResult:
        """Validate trajectory finiteness, joint/actuator bounds, and Cartesian waypoints."""
        if trajectory.num_steps < 2:
            return SafetyCheckResult(safe=False, reason="Trajectory has fewer than 2 steps.")
        if not np.isfinite(trajectory.positions).all():
            return SafetyCheckResult(safe=False, reason="Trajectory positions contain NaN or Inf.")

        j_low = self.kinematics.arm_joint_limits[:, 0]
        j_high = self.kinematics.arm_joint_limits[:, 1]
        if np.any(trajectory.positions < j_low - 1e-5) or np.any(trajectory.positions > j_high + 1e-5):
            return SafetyCheckResult(safe=False, reason="Trajectory exceeds joint position limits.")

        c_low = self.kinematics.arm_ctrl_ranges[:, 0]
        c_high = self.kinematics.arm_ctrl_ranges[:, 1]
        if np.any(trajectory.positions < c_low - 1e-5) or np.any(trajectory.positions > c_high + 1e-5):
            return SafetyCheckResult(safe=False, reason="Trajectory exceeds actuator control limits.")

        if trajectory.cartesian_waypoints is not None:
            for wp in trajectory.cartesian_waypoints:
                res = self.validate_target_workspace(wp)
                if not res.safe:
                    return res

        return SafetyCheckResult(safe=True)
