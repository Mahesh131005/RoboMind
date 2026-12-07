"""Baseline-aware prediction policy and strict Stage 6 checkpoint verification."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

from configs import PathConfig
from planning.schemas import PrimitiveAction
from world_model.action_encoder import ACTION_DIM
from world_model.schemas import WORLD_MODEL_SCHEMA_VERSION
from world_model.state_encoder import STATE_DIM

logger = logging.getLogger("robomind.world_model.prediction_policy")


class CheckpointVerificationError(RuntimeError):
    """Raised when Stage 6 world-model checkpoints/normalizers are missing or incompatible."""


class PredictionMethod(str, Enum):
    """Selectable dynamics prediction methods governed by empirical evidence."""

    LEARNED_WORLD_MODEL = "LEARNED_WORLD_MODEL"
    PERSISTENCE_BASELINE = "PERSISTENCE_BASELINE"
    CONSTANT_VELOCITY_BASELINE = "CONSTANT_VELOCITY_BASELINE"
    GEOMETRY_ONLY_FALLBACK = "GEOMETRY_ONLY_FALLBACK"


@dataclass(frozen=True)
class PredictionPolicyConfig:
    """Thresholds and rules loaded from ``configs/stage7_config.json``."""

    learned_model_min_horizon_s: float = 0.30
    learned_model_preferred_primitives: tuple[str, ...] = ("LIFT_OBJECT", "DESCEND_TO_PLACE")
    baseline_short_horizon_primitives: tuple[str, ...] = (
        "APPROACH_OBJECT",
        "MOVE_TO_TARGET",
        "RETREAT",
        "DESCEND_TO_GRASP",
        "OPEN_GRIPPER",
    )
    geometry_only_primitives: tuple[str, ...] = ("CLOSE_GRIPPER", "VERIFY_PLACEMENT")
    fallback_after_consecutive_high_residuals: int = 2
    high_pos_std_threshold_m: float = 0.005

    @classmethod
    def from_json(cls, config_path: Path | str | None = None) -> PredictionPolicyConfig:
        target = (
            Path(config_path)
            if config_path is not None
            else PathConfig().configs_dir / "stage7_config.json"
        )
        if not target.is_file():
            return cls()
        payload = json.loads(target.read_text(encoding="utf-8"))
        pp = payload.get("prediction_policy", {})
        pr = payload.get("prediction", {})
        return cls(
            learned_model_min_horizon_s=float(pp.get("learned_model_min_horizon_s", 0.30)),
            learned_model_preferred_primitives=tuple(
                str(p) for p in pp.get("learned_model_preferred_primitives", ("LIFT_OBJECT", "DESCEND_TO_PLACE"))
            ),
            baseline_short_horizon_primitives=tuple(
                str(p)
                for p in pp.get(
                    "baseline_short_horizon_primitives",
                    ("APPROACH_OBJECT", "MOVE_TO_TARGET", "RETREAT", "DESCEND_TO_GRASP", "OPEN_GRIPPER"),
                )
            ),
            geometry_only_primitives=tuple(
                str(p) for p in pp.get("geometry_only_primitives", ("CLOSE_GRIPPER", "VERIFY_PLACEMENT"))
            ),
            fallback_after_consecutive_high_residuals=int(
                pp.get("fallback_after_consecutive_high_residuals", 2)
            ),
            high_pos_std_threshold_m=float(pr.get("high_pos_std_threshold_m", 0.005)),
        )


@dataclass(frozen=True)
class PredictionPolicyDecision:
    """Structured explanation of which prediction method was chosen and why."""

    method: PredictionMethod
    reason: str
    primitive_action: str
    horizon_s: float
    is_fallback: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method.value,
            "reason": self.reason,
            "primitive_action": self.primitive_action,
            "horizon_s": self.horizon_s,
            "is_fallback": self.is_fallback,
        }


def verify_world_model_checkpoints(
    checkpoint_dir: Path | str,
    expected_schema_version: str = WORLD_MODEL_SCHEMA_VERSION,
    expected_num_members: int = 3,
) -> dict[str, Any]:
    """Explicitly verify trained Stage 6 checkpoints, schema version, feature dims, and normalizers."""
    ckpt_path = Path(checkpoint_dir).resolve()
    if not ckpt_path.is_dir():
        raise CheckpointVerificationError(f"World-model checkpoint directory missing: {ckpt_path}")

    cfg_file = ckpt_path / "ensemble_config.json"
    norm_file = ckpt_path / "normalizers.json"
    if not cfg_file.is_file() or not norm_file.is_file():
        raise CheckpointVerificationError(
            f"Required Stage 6 checkpoint metadata missing in {ckpt_path} "
            "(expected ensemble_config.json and normalizers.json)."
        )

    cfg_data = json.loads(cfg_file.read_text(encoding="utf-8"))
    norm_data = json.loads(norm_file.read_text(encoding="utf-8"))

    schema = str(cfg_data.get("schema_version", ""))
    if schema != expected_schema_version:
        raise CheckpointVerificationError(
            f"Incompatible ensemble schema_version {schema!r}; expected {expected_schema_version!r}."
        )
    norm_schema = str(norm_data.get("schema_version", ""))
    if norm_schema != expected_schema_version:
        raise CheckpointVerificationError(
            f"Incompatible normalizers schema_version {norm_schema!r}; expected {expected_schema_version!r}."
        )

    members = cfg_data.get("member_files", [])
    if len(members) != expected_num_members:
        raise CheckpointVerificationError(
            f"Expected {expected_num_members} ensemble checkpoints, found {len(members)}."
        )
    for fname in members:
        mfile = ckpt_path / fname
        if not mfile.is_file() or mfile.stat().st_size == 0:
            raise CheckpointVerificationError(f"Missing or empty checkpoint file: {mfile}")

    m_cfg = cfg_data.get("model_config", {})
    if int(m_cfg.get("state_dim", -1)) != STATE_DIM or int(m_cfg.get("action_dim", -1)) != ACTION_DIM:
        raise CheckpointVerificationError(
            f"Checkpoint feature dims ({m_cfg.get('state_dim')}, {m_cfg.get('action_dim')}) "
            f"do not match runtime encoder ({STATE_DIM}, {ACTION_DIM})."
        )

    st_norm = norm_data.get("state_normalizer", {})
    ac_norm = norm_data.get("action_normalizer", {})
    if not bool(st_norm.get("fitted", False)) or not bool(ac_norm.get("fitted", False)):
        raise CheckpointVerificationError("Saved feature normalizers are not fitted.")

    return cfg_data


class BaselineAwarePredictionPolicy:
    """Action- and horizon-aware selector grounded in Stage 6 empirical benchmark findings."""

    def __init__(self, config: PredictionPolicyConfig | None = None) -> None:
        self.config = config or PredictionPolicyConfig.from_json()

    def select_method(
        self,
        primitive_action: PrimitiveAction | str,
        horizon_s: float,
        object_visible: bool = True,
        velocity_estimated: bool = True,
        uncertainty_std_m: float | None = None,
        consecutive_high_residuals: int = 0,
    ) -> PredictionPolicyDecision:
        """Select between learned world model, kinematic baseline, or geometric fallback."""
        prim_name = (
            primitive_action.value
            if isinstance(primitive_action, PrimitiveAction)
            else str(primitive_action)
        )
        cfg = self.config

        if prim_name in cfg.geometry_only_primitives:
            reason = (
                "VERIFY_PLACEMENT uses direct RGB-D camera verification (unsupported by world model)."
                if prim_name == PrimitiveAction.VERIFY_PLACEMENT.value
                else "CLOSE_GRIPPER relies on Stage 5B bilateral tactile contact verification due to higher gripper-stall model std (5.55 mm)."
            )
            decision = PredictionPolicyDecision(PredictionMethod.GEOMETRY_ONLY_FALLBACK, reason, prim_name, horizon_s, True)
            logger.info("PredictionPolicy[%s, %.2fs] -> %s (%s)", prim_name, horizon_s, decision.method.value, reason)
            return decision

        if not object_visible:
            reason = "Target object occluded/invisible in camera observation; falling back to geometric planning."
            decision = PredictionPolicyDecision(PredictionMethod.GEOMETRY_ONLY_FALLBACK, reason, prim_name, horizon_s, True)
            logger.info("PredictionPolicy[%s, %.2fs] -> %s (%s)", prim_name, horizon_s, decision.method.value, reason)
            return decision

        if consecutive_high_residuals >= cfg.fallback_after_consecutive_high_residuals:
            reason = (
                f"Consecutive high prediction residuals ({consecutive_high_residuals}) triggered "
                "conservative fallback to geometric planner."
            )
            decision = PredictionPolicyDecision(PredictionMethod.GEOMETRY_ONLY_FALLBACK, reason, prim_name, horizon_s, True)
            logger.info("PredictionPolicy[%s, %.2fs] -> %s (%s)", prim_name, horizon_s, decision.method.value, reason)
            return decision

        if uncertainty_std_m is not None and uncertainty_std_m > cfg.high_pos_std_threshold_m * 3.0:
            reason = (
                f"High empirical ensemble disagreement ({uncertainty_std_m:.4f} m) triggered conservative geometric fallback."
            )
            decision = PredictionPolicyDecision(PredictionMethod.GEOMETRY_ONLY_FALLBACK, reason, prim_name, horizon_s, True)
            logger.info("PredictionPolicy[%s, %.2fs] -> %s (%s)", prim_name, horizon_s, decision.method.value, reason)
            return decision

        if prim_name in cfg.learned_model_preferred_primitives or horizon_s >= cfg.learned_model_min_horizon_s:
            reason = (
                f"Selected learned ensemble: Stage 6 empirical validation shows superior accuracy for "
                f"{prim_name} / rollout horizon {horizon_s:.2f}s (beats Persistence and Const-Vel at corners & 0.50s)."
            )
            decision = PredictionPolicyDecision(PredictionMethod.LEARNED_WORLD_MODEL, reason, prim_name, horizon_s, False)
            logger.info("PredictionPolicy[%s, %.2fs] -> %s", prim_name, horizon_s, decision.method.value)
            return decision

        if velocity_estimated:
            reason = (
                f"Short-horizon ({horizon_s:.2f}s) smooth {prim_name} uses Constant-Velocity baseline "
                "(lower 0.10s transport MAE in Stage 6 benchmark)."
            )
            decision = PredictionPolicyDecision(PredictionMethod.CONSTANT_VELOCITY_BASELINE, reason, prim_name, horizon_s, False)
        else:
            reason = (
                f"Short-horizon ({horizon_s:.2f}s) {prim_name} without velocity history uses Persistence baseline."
            )
            decision = PredictionPolicyDecision(PredictionMethod.PERSISTENCE_BASELINE, reason, prim_name, horizon_s, False)

        logger.info("PredictionPolicy[%s, %.2fs] -> %s (%s)", prim_name, horizon_s, decision.method.value, reason)
        return decision
