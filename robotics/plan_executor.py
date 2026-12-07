"""Stage 5B PlanExecutor mapping Stage 4 ActionPlans to closed-loop MuJoCo execution."""

from __future__ import annotations

import json
import logging
import math
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

from configs import PathConfig
from language.schemas import SpatialRelation
from perception import SceneObservation
from planning.schemas import (
    PLAN_SCHEMA_VERSION,
    ActionPlan,
    ManipulationTask,
    PlanningStatus,
    PrimitiveAction,
)
from robotics.manipulation_service import ManipulationResult, ManipulationService

logger = logging.getLogger("robomind.robotics.plan_executor")


_PICK_SEQUENCE = [
    PrimitiveAction.APPROACH_OBJECT,
    PrimitiveAction.DESCEND_TO_GRASP,
    PrimitiveAction.CLOSE_GRIPPER,
    PrimitiveAction.LIFT_OBJECT,
]
_MOVE_SEQUENCE = _PICK_SEQUENCE + [
    PrimitiveAction.MOVE_TO_TARGET,
    PrimitiveAction.DESCEND_TO_PLACE,
    PrimitiveAction.OPEN_GRIPPER,
    PrimitiveAction.RETREAT,
    PrimitiveAction.VERIFY_PLACEMENT,
]


@dataclass(frozen=True)
class PlanExecutionResult:
    """Complete Stage 5B execution report for a Stage 4 ActionPlan."""

    execution_id: str
    plan_id: str
    success: bool
    status: str  # SUCCESS, PARTIAL, FAILED, INVALID_PLAN
    original_instruction: str
    completed_tasks: int
    total_tasks: int
    completed_actions: list[str] = field(default_factory=list)
    task_results: list[dict[str, Any]] = field(default_factory=list)
    reason: str | None = None
    log_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)


class PlanExecutor:
    """Validates and executes Stage 4 ActionPlans sequentially with re-observation."""

    def __init__(self, manipulation_service: ManipulationService) -> None:
        self.manipulation_service = manipulation_service

    def validate_plan(self, plan: ActionPlan) -> tuple[bool, str | None]:
        """Validate schema version, status, task structure, poses, and action order."""
        if not isinstance(plan, ActionPlan):
            return False, "Input plan must be an ActionPlan instance."
        if plan.schema_version != PLAN_SCHEMA_VERSION:
            return False, f"Unsupported plan schema_version {plan.schema_version!r}."
        if plan.status != PlanningStatus.SUCCESS:
            return False, f"Cannot execute plan with status {plan.status.value}."
        if not plan.tasks:
            return False, "ActionPlan contains zero tasks."

        for task in plan.tasks:
            if not task.subject_object_id.strip():
                return False, f"Task {task.task_id} has empty subject_object_id."
            px, py, pz = task.pick_pose.as_tuple()
            if not (math.isfinite(px) and math.isfinite(py) and math.isfinite(pz)):
                return False, f"Task {task.task_id} has non-finite pick_pose."

            prims = [a.primitive for a in task.ordered_actions]
            if task.placement_pose is None:
                if prims != _PICK_SEQUENCE:
                    return False, f"Task {task.task_id} has invalid PICK_UP action sequence: {prims}."
            else:
                tx, ty, tz = task.placement_pose.as_tuple()
                if not (math.isfinite(tx) and math.isfinite(ty) and math.isfinite(tz)):
                    return False, f"Task {task.task_id} has non-finite placement_pose."
                if prims != _MOVE_SEQUENCE:
                    return False, f"Task {task.task_id} has invalid MOVE_OBJECT action sequence: {prims}."

            for act in task.ordered_actions:
                if act.object_id != task.subject_object_id:
                    return False, (
                        f"Action {act.step_id} references {act.object_id!r} "
                        f"instead of task subject {task.subject_object_id!r}."
                    )

        return True, None

    def _mark_task_actions(self, task: ManipulationTask, stop_after_pick: bool = False) -> list[str]:
        if stop_after_pick:
            return [
                a.step_id
                for a in task.ordered_actions
                if a.primitive in set(_PICK_SEQUENCE)
            ]
        return [a.step_id for a in task.ordered_actions]

    def execute_plan(
        self,
        plan: ActionPlan,
        initial_observation: SceneObservation | None = None,
        step_callback: Any | None = None,
        cancel_check: Callable[[], bool] | None = None,
        realtime: bool = False,
        save_log: bool = True,
        log_dir: Path | str | None = None,
    ) -> PlanExecutionResult:
        """Execute every ManipulationTask sequentially with re-observation between tasks."""
        exec_id = f"exec_{uuid.uuid4().hex[:8]}"
        valid, err_msg = self.validate_plan(plan)
        if not valid:
            return PlanExecutionResult(
                execution_id=exec_id,
                plan_id=plan.plan_id,
                success=False,
                status="INVALID_PLAN",
                original_instruction=plan.original_instruction,
                completed_tasks=0,
                total_tasks=len(plan.tasks),
                reason=err_msg,
            )

        completed_actions: list[str] = []
        task_results: list[dict[str, Any]] = []
        current_obs = initial_observation or self.manipulation_service.capture_scene_observation()
        initial_obs_by_id = {obj.object_id: obj for obj in current_obs.objects}

        overall_status = "SUCCESS"
        overall_success = True
        failure_reason: str | None = None

        for idx, task in enumerate(plan.tasks):
            if idx > 0:
                # Re-observe scene after the previous cube placement so pick coordinates stay fresh.
                current_obs = self.manipulation_service.capture_scene_observation()

            if task.placement_pose is None:
                res: ManipulationResult = self.manipulation_service.pick_object(
                    object_id=task.subject_object_id,
                    initial_observation=current_obs,
                    step_callback=step_callback,
                    cancel_check=cancel_check,
                    realtime=realtime,
                )
            else:
                place_yaw_rad = 0.0
                if (
                    task.spatial_relation == SpatialRelation.INSIDE
                    and task.destination_object_id is not None
                ):
                    cont_det = initial_obs_by_id.get(task.destination_object_id)
                    if cont_det is not None:
                        place_yaw_rad = self.manipulation_service.grasp_planner.compute_container_placement_yaw(
                            slot_xy=task.placement_pose.as_tuple()[:2],
                            container_center_xy=cont_det.position_world[:2],
                        )
                        release_open_w = min(
                            self.manipulation_service.gripper.config.open_width_m,
                            self.manipulation_service.grasp_planner.config.cube_size_m
                            + self.manipulation_service.grasp_planner.config.place_release_open_margin_m,
                        )
                        env_check = self.manipulation_service.grasp_planner.evaluate_container_release_envelope(
                            target_center_world=task.placement_pose.as_tuple(),
                            container_center_xy=cont_det.position_world[:2],
                            yaw_rad=place_yaw_rad,
                            release_width_m=release_open_w,
                        )
                        logger.info(
                            "Container slot %s (%s): yaw=%.1f deg, min_wall_clr=%.1f mm, rim_clr=%.1f mm",
                            task.task_id,
                            task.subject_object_id,
                            math.degrees(place_yaw_rad),
                            env_check.min_wall_clearance_m * 1000.0,
                            env_check.housing_wall_top_clearance_m * 1000.0,
                        )
                res = self.manipulation_service.pick_and_place(
                    object_id=task.subject_object_id,
                    target_position=task.placement_pose.as_tuple(),
                    initial_observation=current_obs,
                    step_callback=step_callback,
                    cancel_check=cancel_check,
                    realtime=realtime,
                    return_home_after=True,
                    place_yaw_rad=place_yaw_rad,
                )

            task_results.append(
                {
                    "task_id": task.task_id,
                    "result": res.to_dict(),
                }
            )

            if res.success:
                completed_actions.extend(self._mark_task_actions(task))
            else:
                if res.grasp_verified:
                    completed_actions.extend(self._mark_task_actions(task, stop_after_pick=True))
                overall_success = False
                overall_status = "PARTIAL" if res.status == "PARTIAL" or idx > 0 else "FAILED"
                failure_reason = f"Task {task.task_id} ({task.subject_object_id}) failed: {res.reason}"
                break

        result = PlanExecutionResult(
            execution_id=exec_id,
            plan_id=plan.plan_id,
            success=overall_success,
            status=overall_status,
            original_instruction=plan.original_instruction,
            completed_tasks=sum(1 for t in task_results if t["result"]["success"]),
            total_tasks=len(plan.tasks),
            completed_actions=completed_actions,
            task_results=task_results,
            reason=failure_reason,
        )

        if save_log:
            target_dir = (
                Path(log_dir).resolve()
                if log_dir is not None
                else (PathConfig().root_dir / "artifacts" / "stage5b").resolve()
            )
            target_dir.mkdir(parents=True, exist_ok=True)
            log_file = target_dir / f"{exec_id}.json"
            latest_file = target_dir / "latest_execution.json"
            payload = result.to_json(indent=2)
            log_file.write_text(payload, encoding="utf-8")
            latest_file.write_text(payload, encoding="utf-8")
            result = PlanExecutionResult(
                execution_id=result.execution_id,
                plan_id=result.plan_id,
                success=result.success,
                status=result.status,
                original_instruction=result.original_instruction,
                completed_tasks=result.completed_tasks,
                total_tasks=result.total_tasks,
                completed_actions=result.completed_actions,
                task_results=result.task_results,
                reason=result.reason,
                log_path=str(log_file),
            )

        return result
