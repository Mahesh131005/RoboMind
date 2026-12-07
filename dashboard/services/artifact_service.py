"""Artifact discovery, execution-history normalization, and JSON/CSV export service."""

from __future__ import annotations

import csv
import io
import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from configs import PathConfig

logger = logging.getLogger("robomind.dashboard.artifacts")


@dataclass(frozen=True)
class ExecutionRecordSummary:
    """Normalized execution record spanning Stage 5B, Stage 7, and Stage 8 runs."""

    record_id: str
    source_stage: str
    timestamp_iso: str
    instruction: str
    planning_mode: str
    selected_objects: list[str]
    status: str
    success: bool
    completed_tasks: int
    total_tasks: int
    completed_actions_count: int
    safety_stops: int
    recovery_attempts: int
    verification_passed: bool | None
    total_execution_time_s: float | None
    selected_candidate_id: str | None
    mean_residual_m: float | None
    file_path: str
    raw_payload: dict[str, Any] = field(default_factory=dict)


def _iso_from_mtime(path: Path) -> str:
    try:
        dt = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)
        return dt.astimezone().strftime("%Y-%m-%d %H:%M:%S")
    except OSError:
        return "Unavailable"


def _read_json_safe(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception as exc:
        logger.warning("Failed to parse JSON artifact %s: %s", path, exc)
        return None


def _extract_safety_stops_from_tasks(task_results: list[dict[str, Any]]) -> int:
    stops = 0
    for tr in task_results:
        r = tr.get("result", tr) if isinstance(tr, dict) else {}
        if not isinstance(r, dict):
            continue
        if r.get("status") == "SAFETY_STOP":
            stops += 1
        for ev in r.get("contact_events", []):
            if isinstance(ev, dict) and ev.get("is_unexpected"):
                stops += 1
                break
    return stops


def _extract_verification_passed(task_results: list[dict[str, Any]], overall_success: bool) -> bool | None:
    if not task_results:
        return None if not overall_success else True
    flags: list[bool] = []
    for tr in task_results:
        r = tr.get("result", tr) if isinstance(tr, dict) else {}
        if not isinstance(r, dict):
            continue
        if "placement_verified" in r and r["placement_verified"] is not None:
            flags.append(bool(r["placement_verified"]))
        elif "grasp_verified" in r and r["grasp_verified"] is not None:
            flags.append(bool(r["grasp_verified"]))
    if not flags:
        return overall_success
    return all(flags)


class ArtifactService:
    """Reads saved RoboMind AI artifacts (Stages 2–8) without synthesizing missing data."""

    def __init__(self, root_dir: Path | str | None = None) -> None:
        self.paths = PathConfig(root_dir=Path(root_dir) if root_dir is not None else PathConfig().root_dir)
        self.root_dir = self.paths.root_dir
        self.artifacts_dir = self.root_dir / "artifacts"
        self.configs_dir = self.paths.configs_dir

    def read_stage_json(self, relative_path: str) -> dict[str, Any] | None:
        """Read any artifact or config JSON relative to project root."""
        return _read_json_safe(self.root_dir / relative_path)

    def load_stage6_artifacts(self) -> dict[str, Any]:
        """Load Stage 6 dataset metadata, split manifest, training curves, and eval report."""
        return {
            "dataset_metadata": self.read_stage_json("artifacts/stage6/dataset/dataset_metadata.json"),
            "split_manifest": self.read_stage_json("artifacts/stage6/checkpoints/split_manifest.json"),
            "ensemble_config": self.read_stage_json("artifacts/stage6/checkpoints/ensemble_config.json"),
            "training_metrics": self.read_stage_json("artifacts/stage6/checkpoints/training_metrics.json"),
            "evaluation_report": self.read_stage_json("artifacts/stage6/evaluation_report.json"),
            "latest_demo_prediction": self.read_stage_json("artifacts/stage6/latest_demo_prediction.json"),
        }

    def load_stage7_paired_report(self) -> dict[str, Any] | None:
        """Load the canonical Stage 7 paired benchmark report if present."""
        return self.read_stage_json("artifacts/stage7/paired_evaluation_report.json")

    def list_stage8_experiments(self) -> list[dict[str, Any]]:
        """List saved Stage 8 custom experiment JSON reports (newest first)."""
        exp_dir = self.artifacts_dir / "stage8" / "experiments"
        if not exp_dir.is_dir():
            return []
        files = sorted(exp_dir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        out: list[dict[str, Any]] = []
        for f in files:
            payload = _read_json_safe(f)
            if payload is not None:
                payload = dict(payload)
                payload["_file_path"] = str(f)
                payload["_file_name"] = f.name
                out.append(payload)
        return out

    def load_execution_history(self) -> list[ExecutionRecordSummary]:
        """Discover and normalize Stage 5B, Stage 7, and Stage 8 execution records."""
        records: list[ExecutionRecordSummary] = []

        # Stage 5B logs (exclude latest_execution.json duplicate alias if numbered files exist)
        s5_dir = self.artifacts_dir / "stage5b"
        if s5_dir.is_dir():
            for f in sorted(s5_dir.glob("exec_*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
                payload = _read_json_safe(f)
                if payload is None:
                    continue
                rec = self._normalize_stage5b_record(f, payload)
                if rec is not None:
                    records.append(rec)

        # Stage 7 & Stage 8 decision execution logs
        for stage_label, folder in (("Stage 7", self.artifacts_dir / "stage7"), ("Stage 8", self.artifacts_dir / "stage8" / "executions")):
            if not folder.is_dir():
                continue
            for f in sorted(folder.glob("dec_*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
                payload = _read_json_safe(f)
                if payload is None:
                    continue
                rec = self._normalize_stage7_record(f, payload, stage_label=stage_label)
                if rec is not None:
                    records.append(rec)

        records.sort(key=lambda r: r.timestamp_iso, reverse=True)
        return records

    def _normalize_stage5b_record(self, path: Path, payload: dict[str, Any]) -> ExecutionRecordSummary | None:
        exec_id = str(payload.get("execution_id") or path.stem)
        task_results = payload.get("task_results", [])
        if not isinstance(task_results, list):
            task_results = []
        objects: list[str] = []
        total_dur = 0.0
        has_dur = False
        for tr in task_results:
            r = tr.get("result", tr) if isinstance(tr, dict) else {}
            if not isinstance(r, dict):
                continue
            oid = r.get("object_id")
            if oid and oid not in objects:
                objects.append(str(oid))
            gd = r.get("grasp_duration_s") or 0.0
            pd = r.get("place_duration_s") or 0.0
            if isinstance(gd, (int, float)) or isinstance(pd, (int, float)):
                total_dur += float(gd) + float(pd)
                has_dur = True

        success = bool(payload.get("success", False))
        completed_actions = payload.get("completed_actions", [])
        return ExecutionRecordSummary(
            record_id=exec_id,
            source_stage="Stage 5B",
            timestamp_iso=str(payload.get("timestamp") or _iso_from_mtime(path)),
            instruction=str(payload.get("original_instruction") or ""),
            planning_mode="Geometric Baseline (Stage 4+5B)",
            selected_objects=objects,
            status=str(payload.get("status") or ("SUCCESS" if success else "FAILED")),
            success=success,
            completed_tasks=int(payload.get("completed_tasks", 0)),
            total_tasks=int(payload.get("total_tasks", 0)),
            completed_actions_count=len(completed_actions) if isinstance(completed_actions, list) else 0,
            safety_stops=_extract_safety_stops_from_tasks(task_results),
            recovery_attempts=0,
            verification_passed=_extract_verification_passed(task_results, success),
            total_execution_time_s=round(total_dur, 3) if has_dur else None,
            selected_candidate_id=None,
            mean_residual_m=None,
            file_path=str(path),
            raw_payload=payload,
        )

    def _normalize_stage7_record(
        self,
        path: Path,
        payload: dict[str, Any],
        stage_label: str = "Stage 7",
    ) -> ExecutionRecordSummary | None:
        dec_id = str(payload.get("decision_id") or path.stem)
        pr = payload.get("planning_result") or {}
        er = payload.get("execution_result") or {}
        task_results = er.get("task_results", []) if isinstance(er, dict) else []
        if not isinstance(task_results, list):
            task_results = []

        objects: list[str] = []
        for tr in task_results:
            r = tr.get("result", tr) if isinstance(tr, dict) else {}
            if isinstance(r, dict) and r.get("object_id") and r["object_id"] not in objects:
                objects.append(str(r["object_id"]))

        residual_records = er.get("residual_records", []) if isinstance(er, dict) else []
        residuals = [
            float(rr["subject_position_residual_m"])
            for rr in residual_records
            if isinstance(rr, dict) and rr.get("subject_position_residual_m") is not None
        ]
        mean_res = (sum(residuals) / len(residuals)) if residuals else None
        success = bool(payload.get("success", False))
        completed_actions = er.get("completed_actions", []) if isinstance(er, dict) else []

        return ExecutionRecordSummary(
            record_id=dec_id,
            source_stage=stage_label,
            timestamp_iso=str(payload.get("timestamp") or _iso_from_mtime(path)),
            instruction=str(payload.get("instruction") or ""),
            planning_mode="Model-Based (Stage 7)",
            selected_objects=objects,
            status=str(payload.get("status") or ("SUCCESS" if success else "FAILED")),
            success=success,
            completed_tasks=int(er.get("completed_tasks", 0)) if isinstance(er, dict) else 0,
            total_tasks=int(er.get("total_tasks", 0)) if isinstance(er, dict) else 0,
            completed_actions_count=len(completed_actions) if isinstance(completed_actions, list) else 0,
            safety_stops=_extract_safety_stops_from_tasks(task_results),
            recovery_attempts=int(er.get("recovery_attempts", 0)) if isinstance(er, dict) else 0,
            verification_passed=_extract_verification_passed(task_results, success),
            total_execution_time_s=(
                float(payload["total_duration_s"]) if payload.get("total_duration_s") is not None else None
            ),
            selected_candidate_id=pr.get("selected_candidate_id") if isinstance(pr, dict) else None,
            mean_residual_m=round(mean_res, 5) if mean_res is not None else None,
            file_path=str(path),
            raw_payload=payload,
        )

    @staticmethod
    def to_json_bytes(payload: Any) -> bytes:
        """Serialize a dict or dataclasses-derived mapping into UTF-8 JSON bytes."""
        if hasattr(payload, "to_dict"):
            payload = payload.to_dict()
        return json.dumps(payload, indent=2).encode("utf-8")

    @staticmethod
    def benchmark_summary_to_csv_bytes(paired_report: dict[str, Any]) -> bytes:
        """Export summary comparison metrics (baseline vs model-based) as UTF-8 CSV."""
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(["method", "metric", "value"])
        summary = paired_report.get("summary", {})
        for method_key, metrics in summary.items():
            if not isinstance(metrics, dict):
                continue
            for k, v in metrics.items():
                writer.writerow([method_key, k, v])
        return buf.getvalue().encode("utf-8")

    @staticmethod
    def benchmark_trials_to_csv_bytes(paired_report: dict[str, Any]) -> bytes:
        """Export per-trial paired benchmark rows cleanly into UTF-8 CSV."""
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(
            [
                "trial_id",
                "category",
                "instruction",
                "disturbance_mode",
                "baseline_success",
                "baseline_status",
                "baseline_error_m",
                "baseline_safety_stops",
                "baseline_planning_ms",
                "baseline_exec_s",
                "stage7_success",
                "stage7_status",
                "stage7_selected_candidate",
                "stage7_error_m",
                "stage7_safety_stops",
                "stage7_recovery_attempts",
                "stage7_fallback_triggered",
                "stage7_residual_m",
                "stage7_planning_ms",
                "stage7_exec_s",
            ]
        )
        for tr in paired_report.get("trials", []):
            b = tr.get("baseline_stage4_5b") or {}
            m = tr.get("model_based_stage7") or {}
            writer.writerow(
                [
                    tr.get("trial_id", ""),
                    tr.get("category", ""),
                    tr.get("instruction", ""),
                    tr.get("disturbance_mode", ""),
                    b.get("success", ""),
                    b.get("status", ""),
                    b.get("camera_placement_error_m", ""),
                    b.get("safety_stops", ""),
                    b.get("planning_time_ms", ""),
                    b.get("execution_time_s", ""),
                    m.get("success", ""),
                    m.get("status", ""),
                    m.get("selected_candidate", ""),
                    m.get("camera_placement_error_m", ""),
                    m.get("safety_stops", ""),
                    m.get("recovery_attempts", ""),
                    m.get("model_fallback_triggered", ""),
                    m.get("mean_prediction_residual_m", ""),
                    m.get("planning_time_ms", ""),
                    m.get("execution_time_s", ""),
                ]
            )
        return buf.getvalue().encode("utf-8")
