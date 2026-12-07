"""PyTorch object-centric action-conditioned MLP dynamics model and masked loss."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from world_model.action_encoder import ACTION_DIM
from world_model.schemas import CUBE_ORDER
from world_model.state_encoder import STATE_DIM


def select_torch_device(device_spec: str = "auto") -> torch.device:
    """Resolve requested device (``'auto'``, ``'cuda'``, or ``'cpu'``) safely."""
    req = str(device_spec).strip().lower()
    if req == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    if req.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA device requested explicitly, but torch.cuda.is_available() is False")
        return torch.device(req)
    return torch.device(req)


@dataclass(frozen=True)
class DynamicsModelConfig:
    """Hyperparameters and tensor dimensions for the object-centric dynamics MLP."""

    state_dim: int = STATE_DIM
    action_dim: int = ACTION_DIM
    num_objects: int = len(CUBE_ORDER)
    hidden_dims: tuple[int, ...] = (256, 256, 256)
    dropout: float = 0.0
    loss_type: str = "smooth_l1"
    smooth_l1_beta: float = 0.0005
    velocity_loss_weight: float = 0.20

    def to_dict(self) -> dict[str, Any]:
        return {
            "state_dim": self.state_dim,
            "action_dim": self.action_dim,
            "num_objects": self.num_objects,
            "hidden_dims": list(self.hidden_dims),
            "dropout": self.dropout,
            "loss_type": self.loss_type,
            "smooth_l1_beta": self.smooth_l1_beta,
            "velocity_loss_weight": self.velocity_loss_weight,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DynamicsModelConfig:
        return cls(
            state_dim=int(data.get("state_dim", STATE_DIM)),
            action_dim=int(data.get("action_dim", ACTION_DIM)),
            num_objects=int(data.get("num_objects", len(CUBE_ORDER))),
            hidden_dims=tuple(int(h) for h in data.get("hidden_dims", (256, 256, 256))),
            dropout=float(data.get("dropout", 0.0)),
            loss_type=str(data.get("loss_type", "smooth_l1")),
            smooth_l1_beta=float(data.get("smooth_l1_beta", 0.0005)),
            velocity_loss_weight=float(data.get("velocity_loss_weight", 0.20)),
        )


class ActionConditionedDynamicsMLP(nn.Module):
    """Object-centric MLP predicting per-cube delta position (3) and next velocity (3).

    Uses a shared Linear -> ReLU -> Linear -> ReLU -> Linear -> ReLU -> Linear network applied
    uniformly across each cube slot ``i in 0..O-1`` conditioned on robot state, joint command
    deltas, global action context, slot-specific object state/EE-offset, and nearest-neighbor
    cube interactions, with a learned continuous gate preserving static rest stability.
    """

    def __init__(self, config: DynamicsModelConfig | None = None) -> None:
        super().__init__()
        self.config = config or DynamicsModelConfig()
        # Per-object input:
        #   norm_state (71) + norm_action (27)
        #   + slot_one_hot (4) + is_subject (1)
        #   + slot_pos_vel_vis (7) + slot_ee_delta_dist (4)
        #   + min_neighbor_dist (1) + nearest_neighbor_delta (3)
        per_obj_in = self.config.state_dim + self.config.action_dim + self.config.num_objects + 16
        out_dim = 7  # [delta_pos(3), next_vel(3), gate_logit(1)]

        layers: list[nn.Module] = []
        prev = per_obj_in
        for h in self.config.hidden_dims:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.ReLU())
            if self.config.dropout > 0.0:
                layers.append(nn.Dropout(self.config.dropout))
            prev = h
        layers.append(nn.Linear(prev, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(
        self,
        norm_state: torch.Tensor,
        norm_action: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass returning ``(pred_delta_pos (B, O, 3), pred_next_vel (B, O, 3))``."""
        b = norm_state.shape[0]
        o = self.config.num_objects
        device = norm_state.device
        dtype = norm_state.dtype

        # Extract per-object views cleanly from standardized state & action vectors.
        obj_block = norm_state[:, 27 : 27 + 7 * o].view(b, o, 7)
        ee_block = norm_state[:, 27 + 7 * o : 27 + 7 * o + 4 * o].view(b, o, 4)
        pos_view = obj_block[:, :, 0:3]  # (B, O, 3)

        # Pairwise nearest-neighbor interaction context across cube slots.
        diff = pos_view.unsqueeze(2) - pos_view.unsqueeze(1)  # (B, O, O, 3)
        dist = torch.sqrt((diff * diff).sum(dim=-1) + 1e-8)  # (B, O, O)
        eye = torch.eye(o, device=device, dtype=dtype).unsqueeze(0)
        dist_masked = dist + eye * 1e6
        min_dist, nn_idx = torch.min(dist_masked, dim=2)  # (B, O)
        batch_idx = torch.arange(b, device=device).unsqueeze(1).expand(b, o)
        obj_idx = torch.arange(o, device=device).unsqueeze(0).expand(b, o)
        nn_delta = diff[batch_idx, obj_idx, nn_idx]  # (B, O, 3)

        slot_ids = torch.eye(o, device=device, dtype=dtype).unsqueeze(0).expand(b, o, o)
        subj_flags = norm_action[:, 9 : 9 + o].unsqueeze(-1)  # (B, O, 1)

        s_exp = norm_state.unsqueeze(1).expand(b, o, self.config.state_dim)
        a_exp = norm_action.unsqueeze(1).expand(b, o, self.config.action_dim)

        per_obj_x = torch.cat(
            [
                s_exp,
                a_exp,
                slot_ids,
                subj_flags,
                obj_block,
                ee_block,
                min_dist.unsqueeze(-1),
                nn_delta,
            ],
            dim=-1,
        )  # (B, O, per_obj_in)

        raw = self.net(per_obj_x.view(b * o, -1)).view(b, o, 7)
        gate = torch.sigmoid(raw[:, :, 6:7])
        pred_delta_pos = gate * raw[:, :, 0:3]
        pred_next_vel = gate * raw[:, :, 3:6]
        return pred_delta_pos, pred_next_vel


def masked_dynamics_loss(
    pred_delta_pos: torch.Tensor,
    pred_next_vel: torch.Tensor,
    target_delta_pos: torch.Tensor,
    target_next_vel: torch.Tensor,
    valid_mask: torch.Tensor,
    config: DynamicsModelConfig,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute masked regression loss strictly over visible object slots."""
    mask_3d = valid_mask.unsqueeze(-1).expand_as(pred_delta_pos)
    denom = torch.clamp(mask_3d.sum(), min=1.0)

    if config.loss_type == "mse":
        pos_elem = F.mse_loss(pred_delta_pos, target_delta_pos, reduction="none")
        vel_elem = F.mse_loss(pred_next_vel, target_next_vel, reduction="none")
    else:
        pos_elem = F.smooth_l1_loss(
            pred_delta_pos, target_delta_pos, reduction="none", beta=config.smooth_l1_beta
        )
        vel_elem = F.smooth_l1_loss(
            pred_next_vel, target_next_vel, reduction="none", beta=max(config.smooth_l1_beta, 0.005)
        )

    pos_loss = (pos_elem * mask_3d).sum() / denom
    vel_loss = (vel_elem * mask_3d).sum() / denom
    total_loss = pos_loss + config.velocity_loss_weight * vel_loss
    return total_loss, pos_loss, vel_loss
