"""Deep ensemble wrapper for mean state prediction and empirical disagreement uncertainty."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from world_model.action_encoder import ActionFeatureNormalizer
from world_model.dynamics_model import (
    ActionConditionedDynamicsMLP,
    DynamicsModelConfig,
    select_torch_device,
)
from world_model.schemas import CUBE_ORDER, WORLD_MODEL_SCHEMA_VERSION
from world_model.state_encoder import StateFeatureNormalizer


@dataclass(frozen=True)
class EnsemblePredictionBatch:
    """Mean predictions and empirical ensemble disagreement metrics across ``(B, O, 3)``."""

    mean_delta_pos: np.ndarray  # (B, O, 3) m
    mean_next_vel: np.ndarray  # (B, O, 3) m/s
    pos_var: np.ndarray  # (B, O, 3) m^2
    pos_std_per_object: np.ndarray  # (B, O) Euclidean std norm in m
    vel_var: np.ndarray  # (B, O, 3) (m/s)^2
    vel_std_per_object: np.ndarray  # (B, O) Euclidean std norm in m/s
    high_uncertainty_mask: np.ndarray  # (B, O) bool
    high_uncertainty_objects: list[list[str]]
    member_delta_pos: np.ndarray  # (M, B, O, 3)
    member_next_vel: np.ndarray  # (M, B, O, 3)


class WorldModelEnsemble:
    """3-member neural dynamics ensemble providing empirical uncertainty indicators."""

    def __init__(
        self,
        models: list[ActionConditionedDynamicsMLP],
        model_config: DynamicsModelConfig,
        state_normalizer: StateFeatureNormalizer,
        action_normalizer: ActionFeatureNormalizer,
        device: torch.device | str = "auto",
        high_pos_std_threshold_m: float = 0.005,
        high_vel_std_threshold_m_s: float = 0.05,
    ) -> None:
        if not models:
            raise ValueError("WorldModelEnsemble requires at least one trained member model")
        self.device = device if isinstance(device, torch.device) else select_torch_device(device)
        self.model_config = model_config
        self.state_normalizer = state_normalizer
        self.action_normalizer = action_normalizer
        self.models = [m.to(self.device).eval() for m in models]
        self.high_pos_std_threshold_m = float(high_pos_std_threshold_m)
        self.high_vel_std_threshold_m_s = float(high_vel_std_threshold_m_s)

    @property
    def num_members(self) -> int:
        return len(self.models)

    def predict_batch(
        self,
        raw_state_vecs: np.ndarray,
        raw_action_vecs: np.ndarray,
        visibility_masks: np.ndarray | None = None,
    ) -> EnsemblePredictionBatch:
        """Run all ensemble members and compute mean + empirical disagreement variance."""
        st_arr = np.asarray(raw_state_vecs, dtype=np.float32)
        ac_arr = np.asarray(raw_action_vecs, dtype=np.float32)
        if st_arr.ndim == 1:
            st_arr = st_arr[None, :]
        if ac_arr.ndim == 1:
            ac_arr = ac_arr[None, :]

        if not (np.isfinite(st_arr).all() and np.isfinite(ac_arr).all()):
            raise ValueError("Non-finite features passed to WorldModelEnsemble.predict_batch")

        norm_s = torch.from_numpy(self.state_normalizer.transform(st_arr)).to(self.device)
        norm_a = torch.from_numpy(self.action_normalizer.transform(ac_arr)).to(self.device)

        member_dp: list[np.ndarray] = []
        member_nv: list[np.ndarray] = []
        with torch.no_grad():
            for model in self.models:
                dp, nv = model(norm_s, norm_a)
                member_dp.append(dp.detach().cpu().numpy())
                member_nv.append(nv.detach().cpu().numpy())

        stacked_dp = np.stack(member_dp, axis=0)  # (M, B, O, 3)
        stacked_nv = np.stack(member_nv, axis=0)  # (M, B, O, 3)

        if visibility_masks is not None:
            vis = np.asarray(visibility_masks, dtype=np.float32)
            if vis.ndim == 1:
                vis = vis[None, :]
            vis_exp = vis[None, :, :, None]
            stacked_dp = stacked_dp * vis_exp
            stacked_nv = stacked_nv * vis_exp

        mean_dp = stacked_dp.mean(axis=0)
        mean_nv = stacked_nv.mean(axis=0)
        pos_var = stacked_dp.var(axis=0)
        vel_var = stacked_nv.var(axis=0)
        pos_std_obj = np.sqrt(np.maximum(0.0, pos_var.sum(axis=-1)))
        vel_std_obj = np.sqrt(np.maximum(0.0, vel_var.sum(axis=-1)))

        high_mask = (pos_std_obj > self.high_pos_std_threshold_m) | (
            vel_std_obj > self.high_vel_std_threshold_m_s
        )
        high_lists: list[list[str]] = []
        for row in high_mask:
            high_lists.append([CUBE_ORDER[i] for i, flagged in enumerate(row) if flagged])

        return EnsemblePredictionBatch(
            mean_delta_pos=mean_dp,
            mean_next_vel=mean_nv,
            pos_var=pos_var,
            pos_std_per_object=pos_std_obj,
            vel_var=vel_var,
            vel_std_per_object=vel_std_obj,
            high_uncertainty_mask=high_mask,
            high_uncertainty_objects=high_lists,
            member_delta_pos=stacked_dp,
            member_next_vel=stacked_nv,
        )

    def save(self, checkpoint_dir: Path | str, extra_metadata: dict[str, Any] | None = None) -> Path:
        out_dir = Path(checkpoint_dir).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        member_files: list[str] = []
        for idx, model in enumerate(self.models):
            fname = f"member_{idx}.pt"
            torch.save(model.state_dict(), out_dir / fname)
            member_files.append(fname)

        norm_payload = {
            "schema_version": WORLD_MODEL_SCHEMA_VERSION,
            "state_normalizer": self.state_normalizer.to_dict(),
            "action_normalizer": self.action_normalizer.to_dict(),
        }
        (out_dir / "normalizers.json").write_text(json.dumps(norm_payload, indent=2), encoding="utf-8")

        cfg_payload: dict[str, Any] = {
            "schema_version": WORLD_MODEL_SCHEMA_VERSION,
            "num_members": self.num_members,
            "member_files": member_files,
            "model_config": self.model_config.to_dict(),
            "uncertainty": {
                "high_pos_std_threshold_m": self.high_pos_std_threshold_m,
                "high_vel_std_threshold_m_s": self.high_vel_std_threshold_m_s,
                "note": "Empirical ensemble disagreement indicator (not a calibrated probability).",
            },
        }
        if extra_metadata:
            cfg_payload["training_metadata"] = extra_metadata
        (out_dir / "ensemble_config.json").write_text(json.dumps(cfg_payload, indent=2), encoding="utf-8")
        return out_dir

    @classmethod
    def load(
        cls,
        checkpoint_dir: Path | str,
        device: str = "auto",
    ) -> WorldModelEnsemble:
        ckpt_dir = Path(checkpoint_dir).resolve()
        cfg_file = ckpt_dir / "ensemble_config.json"
        norm_file = ckpt_dir / "normalizers.json"
        if not cfg_file.is_file() or not norm_file.is_file():
            raise FileNotFoundError(f"Ensemble checkpoint files missing in {ckpt_dir}")

        cfg_data = json.loads(cfg_file.read_text(encoding="utf-8"))
        norm_data = json.loads(norm_file.read_text(encoding="utf-8"))

        model_cfg = DynamicsModelConfig.from_dict(cfg_data["model_config"])
        state_norm = StateFeatureNormalizer.from_dict(norm_data["state_normalizer"])
        action_norm = ActionFeatureNormalizer.from_dict(norm_data["action_normalizer"])
        torch_dev = select_torch_device(device)

        models: list[ActionConditionedDynamicsMLP] = []
        for fname in cfg_data["member_files"]:
            m = ActionConditionedDynamicsMLP(model_cfg)
            state_dict = torch.load(ckpt_dir / fname, map_location=torch_dev, weights_only=True)
            m.load_state_dict(state_dict)
            models.append(m)

        unc = cfg_data.get("uncertainty", {})
        return cls(
            models=models,
            model_config=model_cfg,
            state_normalizer=state_norm,
            action_normalizer=action_norm,
            device=torch_dev,
            high_pos_std_threshold_m=float(unc.get("high_pos_std_threshold_m", 0.005)),
            high_vel_std_threshold_m_s=float(unc.get("high_vel_std_threshold_m_s", 0.05)),
        )
