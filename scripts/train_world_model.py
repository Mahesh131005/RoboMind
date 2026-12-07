"""CLI script to train the 3-member Stage 6 neural dynamics ensemble."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs import PathConfig, configure_logging
from simulation import load_stage1_config
from world_model.dataset import load_prepared_dataset
from world_model.training import TrainingConfig, train_world_model_ensemble


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Stage 6 PyTorch world-model ensemble.")
    parser.add_argument("--device", type=str, default="auto", help="Device ('auto', 'cuda', or 'cpu').")
    parser.add_argument("--epochs", type=int, default=80, help="Maximum training epochs per member.")
    parser.add_argument("--batch-size", type=int, default=256, help="Training batch size.")
    parser.add_argument("--seed", type=int, default=101, help="Base seed for ensemble members.")
    parser.add_argument("--dataset-dir", type=str, default=None, help="Directory holding transitions.npz.")
    parser.add_argument("--checkpoint-dir", type=str, default=None, help="Output directory for checkpoints.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    sim_cfg = load_stage1_config(root_dir=PROJECT_ROOT)
    configure_logging(sim_cfg.logging, paths=sim_cfg.paths)

    cfg_path = PROJECT_ROOT / "configs" / "world_model_config.json"
    dataset = load_prepared_dataset(dataset_dir=args.dataset_dir, config_path=cfg_path)
    base_tr = TrainingConfig.from_json(cfg_path)
    seeds = (int(args.seed), int(args.seed) + 101, int(args.seed) + 202)
    tr_cfg = TrainingConfig(
        epochs=int(args.epochs),
        batch_size=int(args.batch_size),
        learning_rate=base_tr.learning_rate,
        weight_decay=base_tr.weight_decay,
        early_stopping_patience=base_tr.early_stopping_patience,
        ensemble_seeds=seeds,
        device=args.device,
    )
    ckpt_dir = (
        Path(args.checkpoint_dir)
        if args.checkpoint_dir is not None
        else PathConfig().root_dir / "artifacts" / "stage6" / "checkpoints"
    )
    _, metrics = train_world_model_ensemble(
        dataset=dataset,
        training_config=tr_cfg,
        checkpoint_dir=ckpt_dir,
        world_model_config_path=cfg_path,
    )
    summary = {k: v for k, v in metrics.items() if k != "members"}
    summary["members_summary"] = [
        {k: m[k] for k in ("seed", "epochs_run", "best_epoch", "final_train_loss", "best_val_loss", "duration_s")}
        for m in metrics["members"]
    ]
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
