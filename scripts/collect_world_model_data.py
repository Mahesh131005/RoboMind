"""CLI script to collect Stage 6 MuJoCo physics transitions under artifacts/stage6/dataset/."""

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
from world_model.data_collection import DataCollectionConfig, collect_world_model_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect MuJoCo physics transitions for Stage 6 world model.")
    parser.add_argument("--seed", type=int, default=None, help="Override random seed.")
    parser.add_argument("--output-dir", type=str, default=None, help="Output directory for dataset files.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    sim_cfg = load_stage1_config(root_dir=PROJECT_ROOT)
    configure_logging(sim_cfg.logging, paths=sim_cfg.paths)

    cfg = DataCollectionConfig.from_json(PROJECT_ROOT / "configs" / "world_model_config.json")
    if args.seed is not None:
        cfg = DataCollectionConfig(**{**cfg.__dict__, "seed": int(args.seed)})

    out_dir = (
        Path(args.output_dir)
        if args.output_dir is not None
        else PathConfig().root_dir / "artifacts" / "stage6" / "dataset"
    )
    summary = collect_world_model_dataset(config=cfg, output_dir=out_dir)
    compact = {
        "total_transitions": summary["total_transitions"],
        "num_episodes": summary["num_episodes"],
        "contact_transitions": summary["contact_transitions"],
        "collection_duration_s": summary["collection_duration_s"],
        "action_category_counts": summary["action_category_counts"],
        "episode_category_counts": summary["episode_category_counts"],
        "dataset_path": summary["dataset_path"],
    }
    print(json.dumps(compact, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
