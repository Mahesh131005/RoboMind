"""Deterministic training pipeline for the 3-member Stage 6 world-model ensemble."""

from __future__ import annotations

import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from configs import PathConfig
from world_model.dataset import PreparedWorldModelDataset
from world_model.dynamics_model import (
    ActionConditionedDynamicsMLP,
    DynamicsModelConfig,
    masked_dynamics_loss,
    select_torch_device,
)
from world_model.ensemble import WorldModelEnsemble


@dataclass(frozen=True)
class TrainingConfig:
    """Hyperparameters for deterministic ensemble training (never uses test set)."""

    epochs: int = 80
    batch_size: int = 256
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    early_stopping_patience: int = 12
    ensemble_seeds: tuple[int, ...] = (101, 202, 303)
    device: str = "auto"

    @classmethod
    def from_json(cls, config_path: Path | str | None = None) -> TrainingConfig:
        target = (
            Path(config_path)
            if config_path is not None
            else PathConfig().configs_dir / "world_model_config.json"
        )
        if not target.is_file():
            return cls()
        payload = json.loads(target.read_text(encoding="utf-8"))
        tr = payload.get("training", {})
        return cls(
            epochs=int(tr.get("epochs", 80)),
            batch_size=int(tr.get("batch_size", 256)),
            learning_rate=float(tr.get("learning_rate", 1e-3)),
            weight_decay=float(tr.get("weight_decay", 1e-4)),
            early_stopping_patience=int(tr.get("early_stopping_patience", 12)),
            ensemble_seeds=tuple(int(s) for s in tr.get("ensemble_seeds", (101, 202, 303))),
        )


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _build_tensor_dataset(
    dataset: PreparedWorldModelDataset,
    split_name: str,
) -> TensorDataset:
    split = dataset.train if split_name == "train" else dataset.val
    ns = torch.from_numpy(dataset.state_normalizer.transform(split.state_t))
    na = torch.from_numpy(dataset.action_normalizer.transform(split.action_t))
    dp = torch.from_numpy(split.target_delta_pos)
    nv = torch.from_numpy(split.target_next_vel)
    vm = torch.from_numpy(split.valid_mask)
    return TensorDataset(ns, na, dp, nv, vm)


def train_single_member(
    dataset: PreparedWorldModelDataset,
    model_config: DynamicsModelConfig,
    training_config: TrainingConfig,
    seed: int,
    torch_device: torch.device,
) -> tuple[ActionConditionedDynamicsMLP, dict[str, Any]]:
    """Train one deterministic ensemble member on ``dataset.train`` with early stopping on ``dataset.val``."""
    _seed_everything(seed)
    model = ActionConditionedDynamicsMLP(model_config).to(torch_device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=training_config.learning_rate,
        weight_decay=training_config.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=4, min_lr=1e-5
    )

    train_ds = _build_tensor_dataset(dataset, "train")
    val_ds = _build_tensor_dataset(dataset, "val")

    gen = torch.Generator()
    gen.manual_seed(seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=min(training_config.batch_size, len(train_ds)),
        shuffle=True,
        generator=gen,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=min(training_config.batch_size, len(val_ds)),
        shuffle=False,
    )

    best_val_loss = float("inf")
    best_epoch = 0
    best_state_dict: dict[str, torch.Tensor] | None = None
    no_improve = 0

    train_losses: list[float] = []
    val_losses: list[float] = []

    t0 = time.perf_counter()
    for epoch in range(1, training_config.epochs + 1):
        model.train()
        tr_sum = 0.0
        tr_count = 0
        for ns, na, dp, nv, vm in train_loader:
            ns = ns.to(torch_device)
            na = na.to(torch_device)
            dp = dp.to(torch_device)
            nv = nv.to(torch_device)
            vm = vm.to(torch_device)

            optimizer.zero_grad(set_to_none=True)
            pred_dp, pred_nv = model(ns, na)
            loss, _, _ = masked_dynamics_loss(pred_dp, pred_nv, dp, nv, vm, model_config)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()

            bs = ns.shape[0]
            tr_sum += float(loss.item()) * bs
            tr_count += bs

        avg_tr = tr_sum / max(1, tr_count)
        train_losses.append(avg_tr)

        model.eval()
        val_sum = 0.0
        val_count = 0
        with torch.no_grad():
            for ns, na, dp, nv, vm in val_loader:
                ns = ns.to(torch_device)
                na = na.to(torch_device)
                dp = dp.to(torch_device)
                nv = nv.to(torch_device)
                vm = vm.to(torch_device)
                pred_dp, pred_nv = model(ns, na)
                vloss, _, _ = masked_dynamics_loss(pred_dp, pred_nv, dp, nv, vm, model_config)
                bs = ns.shape[0]
                val_sum += float(vloss.item()) * bs
                val_count += bs

        avg_val = val_sum / max(1, val_count)
        val_losses.append(avg_val)
        scheduler.step(avg_val)

        if avg_val < best_val_loss - 1e-7:
            best_val_loss = avg_val
            best_epoch = epoch
            best_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= training_config.early_stopping_patience:
                break

    if best_state_dict is not None:
        model.load_state_dict(best_state_dict)
    model.eval()

    history = {
        "seed": seed,
        "epochs_run": len(train_losses),
        "best_epoch": best_epoch,
        "final_train_loss": train_losses[-1],
        "best_val_loss": best_val_loss,
        "final_val_loss": val_losses[-1],
        "train_loss_curve": [round(float(v), 7) for v in train_losses],
        "val_loss_curve": [round(float(v), 7) for v in val_losses],
        "duration_s": round(time.perf_counter() - t0, 3),
    }
    return model, history


def train_world_model_ensemble(
    dataset: PreparedWorldModelDataset,
    model_config: DynamicsModelConfig | None = None,
    training_config: TrainingConfig | None = None,
    checkpoint_dir: Path | str | None = None,
    world_model_config_path: Path | str | None = None,
) -> tuple[WorldModelEnsemble, dict[str, Any]]:
    """Train all 3 ensemble members and save checkpoints + metrics under ``artifacts/stage6/checkpoints/``."""
    cfg_path = (
        Path(world_model_config_path)
        if world_model_config_path is not None
        else PathConfig().configs_dir / "world_model_config.json"
    )
    raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}
    m_cfg = model_config or DynamicsModelConfig.from_dict(raw_cfg.get("model", {}))
    t_cfg = training_config or TrainingConfig.from_json(cfg_path)
    unc_cfg = raw_cfg.get("uncertainty", {})

    torch_dev = select_torch_device(t_cfg.device)
    models: list[ActionConditionedDynamicsMLP] = []
    member_histories: list[dict[str, Any]] = []

    t_all = time.perf_counter()
    for seed in t_cfg.ensemble_seeds:
        member, hist = train_single_member(dataset, m_cfg, t_cfg, seed, torch_dev)
        models.append(member)
        member_histories.append(hist)

    ensemble = WorldModelEnsemble(
        models=models,
        model_config=m_cfg,
        state_normalizer=dataset.state_normalizer,
        action_normalizer=dataset.action_normalizer,
        device=torch_dev,
        high_pos_std_threshold_m=float(unc_cfg.get("high_pos_std_threshold_m", 0.005)),
        high_vel_std_threshold_m_s=float(unc_cfg.get("high_vel_std_threshold_m_s", 0.05)),
    )

    param_count = sum(p.numel() for p in models[0].parameters())
    metrics_payload: dict[str, Any] = {
        "device_used": str(torch_dev),
        "cuda_available": bool(torch.cuda.is_available()),
        "torch_version": torch.__version__,
        "parameter_count_per_member": int(param_count),
        "total_training_duration_s": round(time.perf_counter() - t_all, 3),
        "training_config": asdict(t_cfg),
        "model_config": m_cfg.to_dict(),
        "split_sizes": {
            "train_transitions": dataset.train.num_transitions,
            "val_transitions": dataset.val.num_transitions,
            "test_transitions_held_out": dataset.test.num_transitions,
            "train_episodes": dataset.train.unique_episodes,
            "val_episodes": dataset.val.unique_episodes,
            "test_episodes": dataset.test.unique_episodes,
        },
        "mean_best_val_loss": float(np.mean([h["best_val_loss"] for h in member_histories])),
        "mean_final_train_loss": float(np.mean([h["final_train_loss"] for h in member_histories])),
        "members": member_histories,
    }

    ckpt_dir = (
        Path(checkpoint_dir).resolve()
        if checkpoint_dir is not None
        else (PathConfig().root_dir / "artifacts" / "stage6" / "checkpoints").resolve()
    )
    ensemble.save(ckpt_dir, extra_metadata=metrics_payload)
    dataset.save_split_manifest(ckpt_dir / "split_manifest.json")
    (ckpt_dir / "training_metrics.json").write_text(
        json.dumps(metrics_payload, indent=2), encoding="utf-8"
    )
    return ensemble, metrics_payload
