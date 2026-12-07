"""Typed data models and JSON schemas for the Stage 6 predictive world model."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from planning.schemas import PrimitiveAction

WORLD_MODEL_SCHEMA_VERSION = "1.0.0"

CUBE_ORDER: tuple[str, ...] = (
    "cube_red",
    "cube_blue",
    "cube_green",
    "cube_yellow",
)


def require_finite_float(value: float, label: str) -> float:
    """Validate that ``value`` is a finite float."""
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{label} must be finite, got {value!r}")
    return val


def require_finite_tuple(values: Sequence[float] | np.ndarray, expected_len: int, label: str) -> tuple[float, ...]:
    """Validate exact sequence length and finiteness, returning a tuple of floats."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.shape != (expected_len,):
        raise ValueError(f"{label} must have shape ({expected_len},), got {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError(f"{label} contains NaN or Inf values: {values!r}")
    return tuple(float(v) for v in arr)


def require_finite_rot3(matrix: Sequence[Sequence[float]] | np.ndarray, label: str) -> tuple[tuple[float, float, float], ...]:
    """Validate a finite 3x3 orientation matrix and return nested tuples."""
    arr = np.asarray(matrix, dtype=np.float64)
    if arr.shape != (3, 3):
        raise ValueError(f"{label} must have shape (3, 3), got {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError(f"{label} contains NaN or Inf values")
    return tuple(tuple(float(arr[r, c]) for c in range(3)) for r in range(3))


@dataclass(frozen=True)
class WorldObjectState:
    """Object-centric 3D position, velocity, and visibility state for a single scene entity."""

    object_id: str
    position_world: tuple[float, float, float]
    linear_velocity: tuple[float, float, float]
    visible: bool
    object_type: str = "cube"

    def __post_init__(self) -> None:
        if not str(self.object_id).strip():
            raise ValueError("WorldObjectState.object_id must be non-empty")
        if not str(self.object_type).strip():
            raise ValueError("WorldObjectState.object_type must be non-empty")
        pos = require_finite_tuple(self.position_world, 3, f"{self.object_id}.position_world")
        vel = require_finite_tuple(self.linear_velocity, 3, f"{self.object_id}.linear_velocity")
        object.__setattr__(self, "position_world", pos)
        object.__setattr__(self, "linear_velocity", vel)
        object.__setattr__(self, "visible", bool(self.visible))

    def to_dict(self) -> dict[str, Any]:
        return {
            "object_id": self.object_id,
            "position_world": [round(v, 6) for v in self.position_world],
            "linear_velocity": [round(v, 6) for v in self.linear_velocity],
            "visible": self.visible,
            "object_type": self.object_type,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> WorldObjectState:
        return cls(
            object_id=str(data["object_id"]),
            position_world=tuple(float(v) for v in data["position_world"]),  # type: ignore[arg-type]
            linear_velocity=tuple(float(v) for v in data["linear_velocity"]),  # type: ignore[arg-type]
            visible=bool(data["visible"]),
            object_type=str(data.get("object_type", "cube")),
        )


@dataclass(frozen=True)
class WorldState:
    """Structured object-centric + robot proprioceptive state at time ``t``."""

    timestamp: float
    objects: list[WorldObjectState]
    robot_joint_positions: tuple[float, ...]
    robot_joint_velocities: tuple[float, ...]
    end_effector_position: tuple[float, float, float]
    end_effector_orientation: tuple[tuple[float, float, float], ...]
    gripper_width: float
    observation_validity: dict[str, bool] = field(default_factory=dict)
    observation_source: str = "runtime_camera"

    def __post_init__(self) -> None:
        object.__setattr__(self, "timestamp", require_finite_float(self.timestamp, "WorldState.timestamp"))
        object.__setattr__(
            self,
            "robot_joint_positions",
            require_finite_tuple(self.robot_joint_positions, 7, "robot_joint_positions"),
        )
        object.__setattr__(
            self,
            "robot_joint_velocities",
            require_finite_tuple(self.robot_joint_velocities, 7, "robot_joint_velocities"),
        )
        ee_p = require_finite_tuple(self.end_effector_position, 3, "end_effector_position")
        object.__setattr__(self, "end_effector_position", ee_p)
        ee_r = require_finite_rot3(self.end_effector_orientation, "end_effector_orientation")
        object.__setattr__(self, "end_effector_orientation", ee_r)
        gw = require_finite_float(self.gripper_width, "gripper_width")
        if gw < -0.005 or gw > 0.12:
            raise ValueError(f"gripper_width={gw:.4f} m outside plausible range [-0.005, 0.12]")
        object.__setattr__(self, "gripper_width", gw)
        by_id = {o.object_id: o for o in self.objects}
        if len(by_id) != len(self.objects):
            raise ValueError("Duplicate object_id detected in WorldState.objects")
        ordered = [by_id[cid] for cid in CUBE_ORDER if cid in by_id] + [
            o for o in self.objects if o.object_id not in CUBE_ORDER
        ]
        object.__setattr__(self, "objects", ordered)

    def object_map(self) -> dict[str, WorldObjectState]:
        return {obj.object_id: obj for obj in self.objects}

    def get_object(self, object_id: str) -> WorldObjectState | None:
        return self.object_map().get(object_id)

    def visibility_mask(self, object_order: tuple[str, ...] = CUBE_ORDER) -> np.ndarray:
        by_id = self.object_map()
        return np.array(
            [1.0 if (cid in by_id and by_id[cid].visible) else 0.0 for cid in object_order],
            dtype=np.float32,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": WORLD_MODEL_SCHEMA_VERSION,
            "timestamp": round(self.timestamp, 6),
            "observation_source": self.observation_source,
            "objects": [obj.to_dict() for obj in self.objects],
            "robot_joint_positions": [round(v, 6) for v in self.robot_joint_positions],
            "robot_joint_velocities": [round(v, 6) for v in self.robot_joint_velocities],
            "end_effector_position": [round(v, 6) for v in self.end_effector_position],
            "end_effector_orientation": [
                [round(v, 6) for v in row] for row in self.end_effector_orientation
            ],
            "gripper_width": round(self.gripper_width, 6),
            "observation_validity": dict(self.observation_validity),
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> WorldState:
        return cls(
            timestamp=float(data["timestamp"]),
            objects=[WorldObjectState.from_dict(o) for o in data["objects"]],
            robot_joint_positions=tuple(float(v) for v in data["robot_joint_positions"]),
            robot_joint_velocities=tuple(float(v) for v in data["robot_joint_velocities"]),
            end_effector_position=tuple(float(v) for v in data["end_effector_position"]),  # type: ignore[arg-type]
            end_effector_orientation=tuple(
                tuple(float(x) for x in row) for row in data["end_effector_orientation"]
            ),  # type: ignore[arg-type]
            gripper_width=float(data["gripper_width"]),
            observation_validity={str(k): bool(v) for k, v in data.get("observation_validity", {}).items()},
            observation_source=str(data.get("observation_source", "runtime_camera")),
        )


@dataclass(frozen=True)
class RobotAction:
    """Action-conditioning vector passed into the Stage 6 world model."""

    primitive_action: PrimitiveAction | str
    subject_object_id: str | None
    target_joint_positions: tuple[float, ...]
    target_gripper_width: float
    duration_seconds: float
    optional_target_pose: tuple[float, float, float] | None = None

    def __post_init__(self) -> None:
        prim = (
            self.primitive_action
            if isinstance(self.primitive_action, PrimitiveAction)
            else PrimitiveAction(str(self.primitive_action))
        )
        object.__setattr__(self, "primitive_action", prim)
        object.__setattr__(
            self,
            "target_joint_positions",
            require_finite_tuple(self.target_joint_positions, 7, "target_joint_positions"),
        )
        gw = require_finite_float(self.target_gripper_width, "target_gripper_width")
        if gw < -0.005 or gw > 0.12:
            raise ValueError(f"target_gripper_width={gw:.4f} m outside plausible range")
        object.__setattr__(self, "target_gripper_width", gw)
        dur = require_finite_float(self.duration_seconds, "duration_seconds")
        if dur <= 0.0:
            raise ValueError(f"duration_seconds must be > 0, got {dur!r}")
        object.__setattr__(self, "duration_seconds", dur)
        if self.optional_target_pose is not None:
            tp = require_finite_tuple(self.optional_target_pose, 3, "optional_target_pose")
            object.__setattr__(self, "optional_target_pose", tp)

    def to_dict(self) -> dict[str, Any]:
        return {
            "primitive_action": self.primitive_action.value,  # type: ignore[union-attr]
            "subject_object_id": self.subject_object_id,
            "target_joint_positions": [round(v, 6) for v in self.target_joint_positions],
            "target_gripper_width": round(self.target_gripper_width, 6),
            "duration_seconds": round(self.duration_seconds, 6),
            "optional_target_pose": (
                [round(v, 6) for v in self.optional_target_pose]
                if self.optional_target_pose is not None
                else None
            ),
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RobotAction:
        raw_tp = data.get("optional_target_pose")
        return cls(
            primitive_action=PrimitiveAction(str(data["primitive_action"])),
            subject_object_id=data.get("subject_object_id"),
            target_joint_positions=tuple(float(v) for v in data["target_joint_positions"]),
            target_gripper_width=float(data["target_gripper_width"]),
            duration_seconds=float(data["duration_seconds"]),
            optional_target_pose=(
                tuple(float(v) for v in raw_tp) if raw_tp is not None else None  # type: ignore[arg-type]
            ),
        )


@dataclass(frozen=True)
class PredictedWorldState:
    """Predicted future object states with empirical ensemble disagreement metrics."""

    predicted_timestamp: float
    predicted_objects: list[WorldObjectState]
    prediction_horizon_seconds: float
    ensemble_uncertainty: dict[str, Any]
    warnings: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "predicted_timestamp",
            require_finite_float(self.predicted_timestamp, "predicted_timestamp"),
        )
        hz = require_finite_float(self.prediction_horizon_seconds, "prediction_horizon_seconds")
        if hz <= 0.0:
            raise ValueError(f"prediction_horizon_seconds must be > 0, got {hz}")
        object.__setattr__(self, "prediction_horizon_seconds", hz)

    def object_map(self) -> dict[str, WorldObjectState]:
        return {obj.object_id: obj for obj in self.predicted_objects}

    def to_dict(self) -> dict[str, Any]:
        return {
            "predicted_timestamp": round(self.predicted_timestamp, 6),
            "prediction_horizon_seconds": round(self.prediction_horizon_seconds, 6),
            "predicted_objects": [o.to_dict() for o in self.predicted_objects],
            "ensemble_uncertainty": dict(self.ensemble_uncertainty),
            "warnings": list(self.warnings),
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PredictedWorldState:
        return cls(
            predicted_timestamp=float(data["predicted_timestamp"]),
            predicted_objects=[WorldObjectState.from_dict(o) for o in data["predicted_objects"]],
            prediction_horizon_seconds=float(data["prediction_horizon_seconds"]),
            ensemble_uncertainty=dict(data.get("ensemble_uncertainty", {})),
            warnings=[str(w) for w in data.get("warnings", [])],
        )


@dataclass(frozen=True)
class PredictionResult:
    """Complete result wrapper returned by ``WorldModelPredictor.predict(...)``."""

    success: bool
    predicted_state: PredictedWorldState | None
    inference_time_ms: float
    confidence_information: dict[str, Any] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "success": self.success,
            "predicted_state": self.predicted_state.to_dict() if self.predicted_state is not None else None,
            "inference_time_ms": round(self.inference_time_ms, 4),
            "confidence_information": dict(self.confidence_information),
            "errors": list(self.errors),
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PredictionResult:
        raw_ps = data.get("predicted_state")
        return cls(
            success=bool(data["success"]),
            predicted_state=PredictedWorldState.from_dict(raw_ps) if raw_ps is not None else None,
            inference_time_ms=float(data["inference_time_ms"]),
            confidence_information=dict(data.get("confidence_information", {})),
            errors=[str(e) for e in data.get("errors", [])],
        )
