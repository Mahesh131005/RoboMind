"""Stage 7 end-to-end decision execution service coordinating planning, closed-loop execution, monitoring, and recovery."""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from configs import PathConfig
from perception.scene_understanding import SceneObservation
from planning.model_based_planner import ModelBasedPlanResult, ModelBasedPlanner
from planning.planning_service import RobotPlanningState
from planning.schemas import ManipulationTask, PlanningStatus
from robotics.closed_loop_executor import ClosedLoopExecutionResult, ClosedLoopExecutor
from robotics.manipulation_service import ManipulationService
from robotics.recovery_manager import RecoveryManager
from robotics.robot_state import read_robot_state
from world_model.prediction_monitor import PredictionMonitor, PredictionMonitorConfig


@dataclass(frozen=True)
class DecisionExecutionReport:
    """Complete Stage 7 model-based decision and closed-loop execution report."""

    decision_id: str
    success: bool
    status: str
    instruction: str
    planning_result: ModelBasedPlanResult
    execution_result: ClosedLoopExecutionResult | None
    total_duration_s: float
    log_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision_id": self.decision_id,
            "success": self.success,
            "status": self.status,
            "instruction": self.instruction,
            "total_duration_s": round(self.total_duration_s, 3),
            "planning_result": self.planning_result.to_dict(),
            "execution_result": self.execution_result.to_dict() if self.execution_result else None,
            "log_path": self.log_path,
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)


class DecisionExecutionService:
    """Separates Stage 7 planning/scoring from authoritative Stage 5B closed-loop execution."""

    def __init__(
        self,
        manipulation_service: ManipulationService,
        planner: ModelBasedPlanner | None = None,
        stage7_config_path: Path | str | None = None,
    ) -> None:
        self.manipulation_service = manipulation_service
        s7_cfg_p = (
            Path(stage7_config_path)
            if stage7_config_path is not None
            else PathConfig().configs_dir / "stage7_config.json"
        )
        raw = json.loads(s7_cfg_p.read_text(encoding="utf-8")) if s7_cfg_p.is_file() else {}
        cle = raw.get("closed_loop_execution", {})
        max_rec = int(cle.get("max_recovery_attempts", 3))

        self.planner = planner or ModelBasedPlanner(
            robot_model=manipulation_service.model,
            stage7_config_path=s7_cfg_p,
        )
        self.prediction_monitor = PredictionMonitor(PredictionMonitorConfig.from_json(s7_cfg_p))
        self.recovery_manager = RecoveryManager(
            command_service=self.planner.command_service,
            planning_config=self.planner.planning_config,
            max_recovery_attempts=max_rec,
        )
        self.closed_loop_executor = ClosedLoopExecutor(
            manipulation_service=manipulation_service,
            recovery_manager=self.recovery_manager,
            prediction_monitor=self.prediction_monitor,
            planning_config=self.planner.planning_config,
            max_recovery_attempts=max_rec,
        )

    def execute_instruction(
        self,
        instruction: str,
        initial_observation: SceneObservation | None = None,
        pre_pick_hook: Callable[[int, ManipulationTask], None] | None = None,
        pre_place_hook: Callable[[int, ManipulationTask], None] | None = None,
        realtime: bool = False,
        save_log: bool = True,
        log_dir: Path | str | None = None,
    ) -> DecisionExecutionReport:
        """Plan via Stage 6/7 risk scoring, then execute in receding-horizon Stage 5B closed loop."""
        t0 = time.perf_counter()
        decision_id = f"dec_{uuid.uuid4().hex[:8]}"

        obs = initial_observation or self.manipulation_service.capture_scene_observation()
        rstate = read_robot_state(
            self.manipulation_service.model,
            self.manipulation_service.data,
            kinematics=self.manipulation_service.gripper.kinematics,
        )
        cam_params = self.manipulation_service.camera.get_camera_parameters()
        p_rstate = RobotPlanningState(
            end_effector_position=tuple(float(v) for v in rstate.end_effector_position),  # type: ignore[arg-type]
            camera_params=cam_params,
        )

        plan_res = self.planner.create_plan(
            command=instruction,
            scene_observation=obs,
            robot_state=rstate,
            planning_robot_state=p_rstate,
            consecutive_high_residuals=self.prediction_monitor.consecutive_high_residuals,
        )

        if plan_res.status != PlanningStatus.SUCCESS or plan_res.selected_plan is None:
            rep = DecisionExecutionReport(
                decision_id=decision_id,
                success=False,
                status=plan_res.status.value,
                instruction=instruction,
                planning_result=plan_res,
                execution_result=None,
                total_duration_s=time.perf_counter() - t0,
            )
            return self._maybe_save(rep, save_log=save_log, log_dir=log_dir)

        sel_cand = plan_res.selected_candidate
        pred_state = sel_cand.evaluation.predicted_final_state if sel_cand else None
        alt_cands = [sc.candidate for sc in plan_res.ranked_candidates[1:] if not sc.rejected]

        exec_res = self.closed_loop_executor.execute_closed_loop(
            initial_plan=plan_res.selected_plan,
            initial_observation=obs,
            predicted_state=pred_state,
            alternative_candidates=alt_cands,
            pre_pick_hook=pre_pick_hook,
            pre_place_hook=pre_place_hook,
            realtime=realtime,
        )

        rep = DecisionExecutionReport(
            decision_id=decision_id,
            success=exec_res.success,
            status=exec_res.status,
            instruction=instruction,
            planning_result=plan_res,
            execution_result=exec_res,
            total_duration_s=time.perf_counter() - t0,
        )
        return self._maybe_save(rep, save_log=save_log, log_dir=log_dir)

    def _maybe_save(
        self,
        report: DecisionExecutionReport,
        save_log: bool,
        log_dir: Path | str | None,
    ) -> DecisionExecutionReport:
        if not save_log:
            return report
        out_dir = (
            Path(log_dir).resolve()
            if log_dir is not None
            else (PathConfig().root_dir / "artifacts" / "stage7").resolve()
        )
        out_dir.mkdir(parents=True, exist_ok=True)
        out_file = out_dir / f"{report.decision_id}.json"
        latest_file = out_dir / "latest_decision.json"
        payload = report.to_json(indent=2)
        out_file.write_text(payload, encoding="utf-8")
        latest_file.write_text(payload, encoding="utf-8")
        return DecisionExecutionReport(
            decision_id=report.decision_id,
            success=report.success,
            status=report.status,
            instruction=report.instruction,
            planning_result=report.planning_result,
            execution_result=report.execution_result,
            total_duration_s=report.total_duration_s,
            log_path=str(out_file),
        )
