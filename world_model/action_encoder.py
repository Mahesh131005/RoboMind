"""Action encoding and normalization for Stage 5B primitives and continuous robot targets."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from planning.schemas import PrimitiveAction
from world_model.schemas import CUBE_ORDER, RobotAction

PRIMITIVE_ACTION_ORDER: tuple[PrimitiveAction, ...] = (
    PrimitiveAction.APPROACH_OBJECT,
    PrimitiveAction.DESCEND_TO_GRASP,
    PrimitiveAction.CLOSE_GRIPPER,
    PrimitiveAction.LIFT_OBJECT,
    PrimitiveAction.MOVE_TO_TARGET,
    PrimitiveAction.DESCEND_TO_PLACE,
    PrimitiveAction.OPEN_GRIPPER,
    PrimitiveAction.RETREAT,
    PrimitiveAction.VERIFY_PLACEMENT,
)

SUBJECT_OBJECT_ORDER: tuple[str, ...] = CUBE_ORDER + ("none",)


def _build_action_feature_names() -> tuple[str, ...]:
    names: list[str] = []
    for prim in PRIMITIVE_ACTION_ORDER:
        names.append(f"prim_{prim.value}")
    for subj in SUBJECT_OBJECT_ORDER:
        names.append(f"subj_{subj}")
    for i in range(7):
        names.append(f"target_qpos_{i}")
    names.extend(
        [
            "target_gripper_width",
            "duration_seconds",
            "has_target_pose",
            "target_pose_x",
            "target_pose_y",
            "target_pose_z",
        ]
    )
    return tuple(names)


ACTION_FEATURE_NAMES: tuple[str, ...] = _build_action_feature_names()
ACTION_DIM: int = len(ACTION_FEATURE_NAMES)  # 9 + 5 + 7 + 1 + 1 + 4 = 27


@dataclass
class ActionFeatureNormalizer:
    """Feature-wise standardizer fit strictly on training ``RobotAction`` vectors."""

    mean: np.ndarray = field(default_factory=lambda: np.zeros(ACTION_DIM, dtype=np.float32))
    std: np.ndarray = field(default_factory=lambda: np.ones(ACTION_DIM, dtype=np.float32))
    fitted: bool = False

    def fit(self, X: np.ndarray, eps: float = 1e-4) -> ActionFeatureNormalizer:
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != ACTION_DIM:
            raise ValueError(f"Expected shape (N, {ACTION_DIM}), got {arr.shape}")
        if not np.isfinite(arr).all():
            raise ValueError("Cannot fit ActionFeatureNormalizer on non-finite values")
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
            "feature_names": list(ACTION_FEATURE_NAMES),
            "action_dim": ACTION_DIM,
            "fitted": self.fitted,
            "mean": [float(v) for v in self.mean],
            "std": [float(v) for v in self.std],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ActionFeatureNormalizer:
        return cls(
            mean=np.asarray(data["mean"], dtype=np.float32),
            std=np.asarray(data["std"], dtype=np.float32),
            fitted=bool(data.get("fitted", True)),
        )


class ActionEncoder:
    """Consistent Stage 5B ``RobotAction`` -> ``(27,)`` feature encoder."""

    feature_names: tuple[str, ...] = ACTION_FEATURE_NAMES
    action_dim: int = ACTION_DIM

    @staticmethod
    def encode(action: RobotAction) -> np.ndarray:
        vec = np.zeros(ACTION_DIM, dtype=np.float32)
        prim = (
            action.primitive_action
            if isinstance(action.primitive_action, PrimitiveAction)
            else PrimitiveAction(str(action.primitive_action))
        )
        prim_idx = PRIMITIVE_ACTION_ORDER.index(prim)
        vec[prim_idx] = 1.0

        subj_offset = len(PRIMITIVE_ACTION_ORDER)
        subj_name = action.subject_object_id if action.subject_object_id in CUBE_ORDER else "none"
        subj_idx = SUBJECT_OBJECT_ORDER.index(subj_name)
        vec[subj_offset + subj_idx] = 1.0

        cont_offset = subj_offset + len(SUBJECT_OBJECT_ORDER)
        vec[cont_offset : cont_offset + 7] = np.asarray(action.target_joint_positions, dtype=np.float32)
        vec[cont_offset + 7] = float(action.target_gripper_width)
        vec[cont_offset + 8] = float(action.duration_seconds)

        if action.optional_target_pose is not None:
            vec[cont_offset + 9] = 1.0
            vec[cont_offset + 10 : cont_offset + 13] = np.asarray(action.optional_target_pose, dtype=np.float32)

        if not np.isfinite(vec).all():
            raise ValueError("Encoded action vector contains non-finite values")
        return vec

    @staticmethod
    def encode_batch(actions: list[RobotAction]) -> np.ndarray:
        return np.stack([ActionEncoder.encode(a) for a in actions], axis=0)
