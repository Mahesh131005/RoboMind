"""CLI script to evaluate the trained Stage 6 world model vs persistence & constant-velocity baselines."""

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
from world_model.ensemble import WorldModelEnsemble
from world_model.evaluation import evaluate_world_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Stage 6 trained world model on held-out test episodes.")
    parser.add_argument("--device", type=str, default="auto", help="Device ('auto', 'cuda', or 'cpu').")
    parser.add_argument("--dataset-dir", type=str, default=None, help="Directory holding transitions.npz.")
    parser.add_argument("--checkpoint-dir", type=str, default=None, help="Checkpoint directory.")
    parser.add_argument("--output-report", type=str, default=None, help="Output evaluation report JSON path.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    sim_cfg = load_stage1_config(root_dir=PROJECT_ROOT)
    configure_logging(sim_cfg.logging, paths=sim_cfg.paths)

    cfg_path = PROJECT_ROOT / "configs" / "world_model_config.json"
    dataset = load_prepared_dataset(dataset_dir=args.dataset_dir, config_path=cfg_path)
    ckpt_dir = (
        Path(args.checkpoint_dir)
        if args.checkpoint_dir is not None
        else PathConfig().root_dir / "artifacts" / "stage6" / "checkpoints"
    )
    ensemble = WorldModelEnsemble.load(ckpt_dir, device=args.device)
    out_report = (
        Path(args.output_report)
        if args.output_report is not None
        else PathConfig().root_dir / "artifacts" / "stage6" / "evaluation_report.json"
    )
    report = evaluate_world_model(ensemble=ensemble, dataset=dataset, output_report_path=out_report)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
