"""CLI script running paired Baseline (Stage 4+5B) vs Stage 7 Model-Based evaluation trials."""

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
from world_model.stage7_evaluation import run_paired_evaluation


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Stage 7 paired Baseline vs Model-Based benchmark.")
    parser.add_argument("--output-report", type=str, default=None, help="Output JSON report path.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    sim_cfg = load_stage1_config(root_dir=PROJECT_ROOT)
    configure_logging(sim_cfg.logging, paths=sim_cfg.paths)

    out_path = (
        Path(args.output_report)
        if args.output_report is not None
        else PathConfig().root_dir / "artifacts" / "stage7" / "paired_evaluation_report.json"
    )
    report = run_paired_evaluation(output_report_path=out_path)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
