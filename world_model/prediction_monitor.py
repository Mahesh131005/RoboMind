"""Stage 7 runtime prediction error monitor comparing predicted vs RGB-D observed states."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from configs import PathConfig
from world_model.schemas import CUBE_ORDER, PredictedWorldState, WorldState

logger = logging.getLogger("robomind.world_model.prediction_monitor")


@dataclass(frozen=True)
class PredictionMonitorConfig:
    """Thresholds for detecting inaccurate world-model predictions after execution."""

    position_residual_threshold_m: float = 0.045
    velocity_residual_threshold_m_s: float = 0.45
    fallback_after_consecutive_high_residuals: int = 2

    @classmethod
    def from_json(cls, config_path: Path | str | None = None) -> PredictionMonitorConfig:
        target = (
            Path(config_path)
            if config_path is not None
            else PathConfig().configs_dir / "stage7_config.json"
        )
        if not target.is_file():
            return cls()
        payload = json.loads(target.read_text(encoding="utf-8"))
        pm = payload.get("prediction_monitor", {})
        pp = payload.get("prediction_policy", {})
        return cls(
            position_residual_threshold_m=float(pm.get("position_residual_threshold_m", 0.045)),
            velocity_residual_threshold_m_s=float(pm.get("velocity_residual_threshold_m_s", 0.45)),
            fallback_after_consecutive_high_residuals=int(
                pp.get("fallback_after_consecutive_high_residuals", 2)
            ),
        )


@dataclass(frozen=True)
class PredictionResidualRecord:
    """Comparison record between a Stage 6 prediction and post-action RGB-D observation."""

    phase: str
    action_category: str
    subject_object_id: str
    max_position_residual_m: float
    subject_position_residual_m: float
    subject_velocity_residual_m_s: float
    observed_displacement_m: float
    ensemble_disagreement_m: float
    per_object_position_residuals_m: dict[str, float]
    is_inaccurate: bool
    replan_recommended: bool
    fallback_to_geometric: bool
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "phase": self.phase,
            "action_category": self.action_category,
            "subject_object_id": self.subject_object_id,
            "max_position_residual_m": round(float(self.max_position_residual_m), 5),
            "subject_position_residual_m": round(float(self.subject_position_residual_m), 5),
            "subject_velocity_residual_m_s": round(float(self.subject_velocity_residual_m_s), 5),
            "observed_displacement_m": round(float(self.observed_displacement_m), 5),
            "ensemble_disagreement_m": round(float(self.ensemble_disagreement_m), 5),
            "per_object_position_residuals_m": {
                k: round(float(v), 5) for k, v in self.per_object_position_residuals_m.items()
            },
            "is_inaccurate": self.is_inaccurate,
            "replan_recommended": self.replan_recommended,
            "fallback_to_geometric": self.fallback_to_geometric,
            "note": self.note,
        }


class PredictionMonitor:
    """Tracks runtime prediction vs RGB-D observation residuals without conflating them with hardware faults."""

    def __init__(self, config: PredictionMonitorConfig | None = None) -> None:
        self.config = config or PredictionMonitorConfig.from_json()
        self.history: list[PredictionResidualRecord] = []
        self.consecutive_high_residuals: int = 0

    def reset(self) -> None:
        self.history.clear()
        self.consecutive_high_residuals = 0

    def evaluate_residual(
        self,
        phase: str,
        action_category: str,
        subject_object_id: str,
        initial_state: WorldState,
        predicted_state: PredictedWorldState | None,
        observed_state: WorldState,
        expected_target_position: tuple[float, float, float] | None = None,
    ) -> PredictionResidualRecord:
        """Compare predicted vs freshly observed RGB-D states and flag replanning when inaccurate."""
        obs_map = observed_state.object_map()
        init_map = initial_state.object_map()

        subj_init = init_map.get(subject_object_id)
        subj_obs = obs_map.get(subject_object_id)
        if subj_init is not None and subj_obs is not None and subj_init.visible and subj_obs.visible:
            obs_disp = float(
                np.linalg.norm(np.array(subj_obs.position_world) - np.array(subj_init.position_world))
            )
        else:
            obs_disp = 0.0

        per_obj_res: dict[str, float] = {}
        subj_vel_res = 0.0
        ens_disagreement = 0.0

        if predicted_state is not None:
            pred_map = predicted_state.object_map()
            ens_disagreement = float(predicted_state.ensemble_uncertainty.get("max_position_std_m", 0.0))
            for cid in CUBE_ORDER:
                po = pred_map.get(cid)
                oo = obs_map.get(cid)
                if po is not None and oo is not None and po.visible and oo.visible:
                    # Compare predicted position (or expected post-segment goal if full segment ran)
                    ref_pos = (
                        np.array(expected_target_position, dtype=np.float64)
                        if (cid == subject_object_id and expected_target_position is not None)
                        else np.array(po.position_world, dtype=np.float64)
                    )
                    per_obj_res[cid] = float(np.linalg.norm(ref_pos - np.array(oo.position_world)))
            if subject_object_id in pred_map and subject_object_id in obs_map:
                p_sub = pred_map[subject_object_id]
                o_sub = obs_map[subject_object_id]
                if p_sub.visible and o_sub.visible:
                    subj_vel_res = float(
                        np.linalg.norm(np.array(p_sub.linear_velocity) - np.array(o_sub.linear_velocity))
                    )
        else:
            if expected_target_position is not None and subj_obs is not None and subj_obs.visible:
                per_obj_res[subject_object_id] = float(
                    np.linalg.norm(np.array(expected_target_position) - np.array(subj_obs.position_world))
                )

        max_res = max(per_obj_res.values()) if per_obj_res else 0.0
        subj_res = per_obj_res.get(subject_object_id, 0.0)

        inaccurate = (
            max_res > self.config.position_residual_threshold_m
            or subj_vel_res > self.config.velocity_residual_threshold_m_s
        )
        if inaccurate:
            self.consecutive_high_residuals += 1
            note = (
                f"Prediction residual ({max_res*100:.2f} cm) exceeded threshold "
                f"({self.config.position_residual_threshold_m*100:.2f} cm); requesting fresh re-observation "
                "and replanning (not a hardware/collision fault)."
            )
            logger.warning("PredictionMonitor[%s/%s]: %s", phase, subject_object_id, note)
        else:
            self.consecutive_high_residuals = 0
            note = f"Observed state matches prediction within {max_res*100:.2f} cm."

        fallback = self.consecutive_high_residuals >= self.config.fallback_after_consecutive_high_residuals
        rec = PredictionResidualRecord(
            phase=phase,
            action_category=action_category,
            subject_object_id=subject_object_id,
            max_position_residual_m=max_res,
            subject_position_residual_m=subj_res,
            subject_velocity_residual_m_s=subj_vel_res,
            observed_displacement_m=obs_disp,
            ensemble_disagreement_m=ens_disagreement,
            per_object_position_residuals_m=per_obj_res,
            is_inaccurate=inaccurate,
            replan_recommended=inaccurate,
            fallback_to_geometric=fallback,
            note=note,
        )
        self.history.append(rec)
        return rec
