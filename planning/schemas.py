"""Typed planning data models and JSON schemas for Stage 4."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from language.schemas import ReferenceFrame, SpatialRelation


PLAN_SCHEMA_VERSION = "1.0.0"
IK_NOT_VERIFIED_LABEL = "NOT_YET_VERIFIED"


class PlanningStatus(str, Enum):
    """Outcome statuses for Stage 4 task and placement planning."""

    SUCCESS = "SUCCESS"
    PARTIAL = "PARTIAL"
    INFEASIBLE = "INFEASIBLE"
    INVALID = "INVALID"
    AMBIGUOUS = "AMBIGUOUS"


class PrimitiveAction(str, Enum):
    """Ordered manipulation primitives consumed by Stage 5 execution."""

    APPROACH_OBJECT = "APPROACH_OBJECT"
    DESCEND_TO_GRASP = "DESCEND_TO_GRASP"
    CLOSE_GRIPPER = "CLOSE_GRIPPER"
    LIFT_OBJECT = "LIFT_OBJECT"
    MOVE_TO_TARGET = "MOVE_TO_TARGET"
    DESCEND_TO_PLACE = "DESCEND_TO_PLACE"
    OPEN_GRIPPER = "OPEN_GRIPPER"
    RETREAT = "RETREAT"
    VERIFY_PLACEMENT = "VERIFY_PLACEMENT"


class OrientationHint(str, Enum):
    """Symbolic end-effector orientation policy (no arbitrary joint/quat guesses)."""

    TOP_DOWN = "TOP_DOWN"


class FeasibilitySeverity(str, Enum):
    """Severity levels for geometric and safety feasibility checks."""

    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"


def _require_finite(value: float, label: str) -> float:
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{label} must be finite, got {value!r}")
    return val


@dataclass(frozen=True)
class Pose3D:
    """Target 3D position with symbolic orientation hint and reference frame."""

    x: float
    y: float
    z: float
    orientation_hint: OrientationHint = OrientationHint.TOP_DOWN
    reference_frame: ReferenceFrame = ReferenceFrame.WORLD

    def __post_init__(self) -> None:
        object.__setattr__(self, "x", _require_finite(self.x, "Pose3D.x"))
        object.__setattr__(self, "y", _require_finite(self.y, "Pose3D.y"))
        object.__setattr__(self, "z", _require_finite(self.z, "Pose3D.z"))

    def as_tuple(self) -> tuple[float, float, float]:
        return (self.x, self.y, self.z)

    def to_dict(self) -> dict[str, Any]:
        return {
            "position": {
                "x": self.x,
                "y": self.y,
                "z": self.z,
            },
            "orientation_hint": self.orientation_hint.value,
            "reference_frame": self.reference_frame.value,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Pose3D:
        pos = data["position"]
        return cls(
            x=float(pos["x"]),
            y=float(pos["y"]),
            z=float(pos["z"]),
            orientation_hint=OrientationHint(
                data.get("orientation_hint", OrientationHint.TOP_DOWN.value)
            ),
            reference_frame=ReferenceFrame(
                data.get("reference_frame", ReferenceFrame.WORLD.value)
            ),
        )


@dataclass(frozen=True)
class PlannedAction:
    """Single manipulation primitive step within a ManipulationTask."""

    step_id: str
    primitive: PrimitiveAction
    object_id: str
    target_pose: Pose3D | None
    description: str
    preconditions: list[str] = field(default_factory=list)
    expected_outcome: str = ""
    safety_constraints: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_id": self.step_id,
            "primitive": self.primitive.value,
            "object_id": self.object_id,
            "target_pose": self.target_pose.to_dict() if self.target_pose is not None else None,
            "description": self.description,
            "preconditions": list(self.preconditions),
            "expected_outcome": self.expected_outcome,
            "safety_constraints": list(self.safety_constraints),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PlannedAction:
        raw_pose = data.get("target_pose")
        return cls(
            step_id=str(data["step_id"]),
            primitive=PrimitiveAction(data["primitive"]),
            object_id=str(data["object_id"]),
            target_pose=Pose3D.from_dict(raw_pose) if raw_pose is not None else None,
            description=str(data["description"]),
            preconditions=[str(p) for p in data.get("preconditions", [])],
            expected_outcome=str(data.get("expected_outcome", "")),
            safety_constraints=[str(s) for s in data.get("safety_constraints", [])],
        )


@dataclass(frozen=True)
class ManipulationTask:
    """Single-object pick or pick-and-place task with ordered action primitives."""

    task_id: str
    subject_object_id: str
    destination_object_id: str | None
    spatial_relation: SpatialRelation | None
    pick_pose: Pose3D
    placement_pose: Pose3D | None
    ordered_actions: list[PlannedAction]
    status: PlanningStatus
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "subject_object_id": self.subject_object_id,
            "destination_object_id": self.destination_object_id,
            "spatial_relation": (
                self.spatial_relation.value if self.spatial_relation is not None else None
            ),
            "pick_pose": self.pick_pose.to_dict(),
            "placement_pose": (
                self.placement_pose.to_dict() if self.placement_pose is not None else None
            ),
            "ordered_actions": [a.to_dict() for a in self.ordered_actions],
            "status": self.status.value,
            "warnings": list(self.warnings),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ManipulationTask:
        raw_rel = data.get("spatial_relation")
        raw_place = data.get("placement_pose")
        return cls(
            task_id=str(data["task_id"]),
            subject_object_id=str(data["subject_object_id"]),
            destination_object_id=data.get("destination_object_id"),
            spatial_relation=SpatialRelation(raw_rel) if raw_rel is not None else None,
            pick_pose=Pose3D.from_dict(data["pick_pose"]),
            placement_pose=Pose3D.from_dict(raw_place) if raw_place is not None else None,
            ordered_actions=[PlannedAction.from_dict(a) for a in data.get("ordered_actions", [])],
            status=PlanningStatus(data["status"]),
            warnings=[str(w) for w in data.get("warnings", [])],
        )


@dataclass(frozen=True)
class FeasibilityResult:
    """Result of an individual geometric, spatial, or safety validation check."""

    check_name: str
    passed: bool
    severity: FeasibilitySeverity
    message: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "check_name": self.check_name,
            "passed": self.passed,
            "severity": self.severity.value,
            "message": self.message,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FeasibilityResult:
        return cls(
            check_name=str(data["check_name"]),
            passed=bool(data["passed"]),
            severity=FeasibilitySeverity(data["severity"]),
            message=str(data["message"]),
        )


@dataclass(frozen=True)
class ActionPlan:
    """Complete Stage 4 manipulation plan output (non-executing)."""

    plan_id: str
    schema_version: str
    status: PlanningStatus
    original_instruction: str
    selected_objects: list[str]
    tasks: list[ManipulationTask]
    ordered_actions: list[PlannedAction]
    total_step_count: int
    planning_time_ms: float
    warnings: list[str] = field(default_factory=list)
    feasibility_checks: list[FeasibilityResult] = field(default_factory=list)
    ik_reachability: str = IK_NOT_VERIFIED_LABEL
    execution_note: str = "Plan generated only. Robot movements have not been executed."

    def to_dict(self) -> dict[str, Any]:
        return {
            "plan_id": self.plan_id,
            "schema_version": self.schema_version,
            "status": self.status.value,
            "original_instruction": self.original_instruction,
            "selected_objects": list(self.selected_objects),
            "tasks": [t.to_dict() for t in self.tasks],
            "ordered_actions": [a.to_dict() for a in self.ordered_actions],
            "total_step_count": self.total_step_count,
            "planning_time_ms": self.planning_time_ms,
            "warnings": list(self.warnings),
            "feasibility_checks": [c.to_dict() for c in self.feasibility_checks],
            "ik_reachability": self.ik_reachability,
            "execution_note": self.execution_note,
        }

    def to_json(self, indent: int = 2) -> str:
        """Serialize ActionPlan to formatted JSON."""
        return json.dumps(self.to_dict(), indent=indent)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ActionPlan:
        return cls(
            plan_id=str(data["plan_id"]),
            schema_version=str(data.get("schema_version", PLAN_SCHEMA_VERSION)),
            status=PlanningStatus(data["status"]),
            original_instruction=str(data["original_instruction"]),
            selected_objects=[str(s) for s in data.get("selected_objects", [])],
            tasks=[ManipulationTask.from_dict(t) for t in data.get("tasks", [])],
            ordered_actions=[PlannedAction.from_dict(a) for a in data.get("ordered_actions", [])],
            total_step_count=int(data["total_step_count"]),
            planning_time_ms=float(data["planning_time_ms"]),
            warnings=[str(w) for w in data.get("warnings", [])],
            feasibility_checks=[
                FeasibilityResult.from_dict(c) for c in data.get("feasibility_checks", [])
            ],
            ik_reachability=str(data.get("ik_reachability", IK_NOT_VERIFIED_LABEL)),
            execution_note=str(
                data.get(
                    "execution_note",
                    "Plan generated only. Robot movements have not been executed.",
                )
            ),
        )

    @classmethod
    def from_json(cls, payload: str) -> ActionPlan:
        """Deserialize ActionPlan from a JSON string."""
        return cls.from_dict(json.loads(payload))
