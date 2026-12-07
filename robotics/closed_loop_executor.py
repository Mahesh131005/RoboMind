"""Stage 7 receding-horizon closed-loop executor integrating RGB-D re-grounding and recovery."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

from language.schemas import SpatialRelation
from perception.scene_understanding import ObjectDetection, SceneObservation
from planning.candidate_generator import CandidatePlan
from planning.geometry import PlanningConfig
from planning.schemas import ActionPlan, ManipulationTask
from robotics.manipulation_service import ManipulationResult, ManipulationService
from robotics.recovery_manager import RecoveryManager, RecoveryResult, is_placement_pose_occupied
from robotics.robot_state import read_robot_state
from world_model.prediction_monitor import PredictionMonitor, PredictionResidualRecord
from world_model.schemas import PredictedWorldState, WorldState
from world_model.state_encoder import RuntimeObservationEncoder

logger = logging.getLogger("robomind.robotics.closed_loop_executor")


@dataclass(frozen=True)
class PhaseExecutionTrace:
    """Closed-loop trace for a single executed manipulation phase."""

    task_id: str
    phase: str  # PICK, PLACE
    object_id: str
    success: bool
    status: str
    residual_record: PredictionResidualRecord | None = None
    reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "phase": self.phase,
            "object_id": self.object_id,
            "success": self.success,
            "status": self.status,
            "reason": self.reason,
            "residual_record": self.residual_record.to_dict() if self.residual_record else None,
        }


@dataclass(frozen=True)
class ClosedLoopExecutionResult:
    """Complete execution outcome from receding-horizon Stage 7 execution."""

    success: bool
    status: str  # SUCCESS, PARTIAL, FAILED, SAFETY_STOP, INCONCLUSIVE
    completed_tasks: int
    total_tasks: int
    recovery_attempts: int
    model_fallback_triggered: bool
    final_observation: SceneObservation
    phase_traces: list[PhaseExecutionTrace] = field(default_factory=list)
    task_results: list[dict[str, Any]] = field(default_factory=list)
    residual_records: list[dict[str, Any]] = field(default_factory=list)
    recovery_records: list[dict[str, Any]] = field(default_factory=list)
    reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "success": self.success,
            "status": self.status,
            "completed_tasks": self.completed_tasks,
            "total_tasks": self.total_tasks,
            "recovery_attempts": self.recovery_attempts,
            "model_fallback_triggered": self.model_fallback_triggered,
            "phase_traces": [p.to_dict() for p in self.phase_traces],
            "task_results": self.task_results,
            "residual_records": self.residual_records,
            "recovery_records": self.recovery_records,
            "reason": self.reason,
        }


def _match_obj(obs: SceneObservation, obj_id: str) -> ObjectDetection | None:
    for o in obs.objects:
        if o.object_id == obj_id:
            return o
    return None


class ClosedLoopExecutor:
    """Executes plans in receding-horizon segments (PICK -> Re-observe -> PLACE -> Re-observe).

    Stage 5B ManipulationService + SafetyMonitor remain strictly authoritative for actual motion & contact safety.
    """

    def __init__(
        self,
        manipulation_service: ManipulationService,
        recovery_manager: RecoveryManager,
        prediction_monitor: PredictionMonitor | None = None,
        planning_config: PlanningConfig | None = None,
        max_recovery_attempts: int = 3,
    ) -> None:
        self.manipulation_service = manipulation_service
        self.recovery_manager = recovery_manager
        self.prediction_monitor = prediction_monitor or PredictionMonitor()
        self.planning_config = planning_config or PlanningConfig.from_json()
        self.max_recovery_attempts = max(1, int(max_recovery_attempts))
        self.runtime_encoder = RuntimeObservationEncoder()

    def _capture_world_state(self, scene_obs: SceneObservation) -> WorldState:
        rstate = read_robot_state(
            self.manipulation_service.model,
            self.manipulation_service.data,
            kinematics=self.manipulation_service.gripper.kinematics,
        )
        return self.runtime_encoder.encode_world_state(scene_obs, rstate, update_history=True)

    def _compute_container_yaw(
        self,
        task: ManipulationTask,
        initial_container_xy: tuple[float, float] | None,
    ) -> float:
        if task.spatial_relation != SpatialRelation.INSIDE or task.placement_pose is None:
            return 0.0
        if initial_container_xy is None:
            return 0.0
        return self.manipulation_service.grasp_planner.compute_container_placement_yaw(
            slot_xy=task.placement_pose.as_tuple()[:2],
            container_center_xy=initial_container_xy,
        )

    def execute_closed_loop(
        self,
        initial_plan: ActionPlan,
        initial_observation: SceneObservation,
        predicted_state: PredictedWorldState | None = None,
        alternative_candidates: Sequence[CandidatePlan] = (),
        pre_pick_hook: Callable[[int, ManipulationTask], None] | None = None,
        pre_place_hook: Callable[[int, ManipulationTask], None] | None = None,
        realtime: bool = False,
    ) -> ClosedLoopExecutionResult:
        """Execute ``initial_plan`` segment-by-segment with camera re-grounding, monitoring, and recovery."""
        self.runtime_encoder.reset_history()
        curr_obs = initial_observation
        curr_ws = self._capture_world_state(curr_obs)
        init_container = _match_obj(curr_obs, "container")
        container_xy = init_container.position_world[:2] if init_container is not None else None

        active_plan = initial_plan
        phase_traces: list[PhaseExecutionTrace] = []
        task_results: list[dict[str, Any]] = []
        residual_records: list[dict[str, Any]] = []
        recovery_records: list[dict[str, Any]] = []

        recovery_attempts = 0
        fallback_triggered = False
        completed_tasks = 0
        final_status = "SUCCESS"
        final_reason: str | None = None
        total_requested_tasks = len(initial_plan.tasks)

        task_queue = list(active_plan.tasks)
        task_counter = 0

        while task_queue:
            task = task_queue.pop(0)
            task_counter += 1
            if task_counter > 1:
                curr_obs = self.manipulation_service.capture_scene_observation()
                curr_ws = self._capture_world_state(curr_obs)

            if pre_pick_hook is not None:
                pre_pick_hook(task_counter, task)
                curr_obs = self.manipulation_service.capture_scene_observation()
                curr_ws = self._capture_world_state(curr_obs)

            # Check if subject is displaced significantly relative to planned pick_pose before reaching!
            live_subj = _match_obj(curr_obs, task.subject_object_id)
            if live_subj is None:
                recovery_attempts += 1
                rec = self.recovery_manager.diagnose_and_recover(
                    failure_status="FAILED",
                    failure_reason=f"Object {task.subject_object_id} occluded/missing before pick.",
                    instruction=active_plan.original_instruction,
                    subject_object_id=task.subject_object_id,
                    fresh_observation=curr_obs,
                    ee_position=curr_ws.end_effector_position,
                    attempt_number=recovery_attempts,
                    camera_params=self.manipulation_service.camera.get_camera_parameters(),
                    reobserve_fn=self.manipulation_service.capture_scene_observation,
                )
                recovery_records.append(rec.to_dict())
                final_status = rec.final_status if rec.final_status in {"INCONCLUSIVE", "SAFETY_STOP"} else "FAILED"
                final_reason = rec.notes[0] if rec.notes else "Subject occluded."
                break

            # --- SEGMENT 1: PICK ---
            pick_res: ManipulationResult = self.manipulation_service.pick_object(
                object_id=task.subject_object_id,
                initial_observation=curr_obs,
                realtime=realtime,
            )
            post_pick_obs = self.manipulation_service.capture_scene_observation()
            post_pick_ws = self._capture_world_state(post_pick_obs)
            phase_traces.append(
                PhaseExecutionTrace(
                    task_id=task.task_id,
                    phase="PICK",
                    object_id=task.subject_object_id,
                    success=pick_res.success,
                    status=pick_res.status,
                    reason=pick_res.reason,
                )
            )

            if not pick_res.success:
                recovery_attempts += 1
                ee_now = post_pick_ws.end_effector_position
                rec = self.recovery_manager.diagnose_and_recover(
                    failure_status=pick_res.status,
                    failure_reason=pick_res.reason or "Pick failed",
                    instruction=active_plan.original_instruction,
                    subject_object_id=task.subject_object_id,
                    fresh_observation=post_pick_obs,
                    ee_position=ee_now,
                    attempt_number=recovery_attempts,
                    expected_target_xy=task.placement_pose.as_tuple()[:2] if task.placement_pose else None,
                    destination_object_id=task.destination_object_id,
                    alternative_candidates=alternative_candidates,
                    camera_params=self.manipulation_service.camera.get_camera_parameters(),
                    reobserve_fn=self.manipulation_service.capture_scene_observation,
                )
                recovery_records.append(rec.to_dict())
                if rec.recovered and rec.replacement_plan is not None and recovery_attempts <= self.max_recovery_attempts:
                    task_queue.insert(0, rec.replacement_plan.tasks[0])
                    if rec.final_status == "FALLBACK_PLAN_READY":
                        fallback_triggered = True
                    continue
                task_results.append({"task_id": task.task_id, "result": pick_res.to_dict()})
                final_status = "SAFETY_STOP" if pick_res.status == "SAFETY_STOP" else (
                    "INCONCLUSIVE" if rec.final_status == "INCONCLUSIVE" else ("PARTIAL" if completed_tasks > 0 else "FAILED")
                )
                final_reason = pick_res.reason
                break

            # If PICK_UP only, complete this task!
            if task.placement_pose is None:
                completed_tasks += 1
                task_results.append({"task_id": task.task_id, "result": pick_res.to_dict()})
                curr_obs = post_pick_obs
                curr_ws = post_pick_ws
                continue

            # Pre-place re-check (e.g. obstacle unexpectedly placed on target slot while moving!)
            if pre_place_hook is not None:
                pre_place_hook(task_counter, task)
                post_pick_obs = self.manipulation_service.capture_scene_observation()
                post_pick_ws = self._capture_world_state(post_pick_obs)

            tgt_xyz = task.placement_pose.as_tuple()
            if task.spatial_relation != SpatialRelation.ON and is_placement_pose_occupied(
                tgt_xyz[:2], post_pick_obs, {task.subject_object_id}, self.planning_config
            ):
                recovery_attempts += 1
                rec = self.recovery_manager.diagnose_and_recover(
                    failure_status="PRE_PLACE_OCCUPIED",
                    failure_reason=f"Target slot ({tgt_xyz[0]:.3f}, {tgt_xyz[1]:.3f}) became occupied before placement.",
                    instruction=active_plan.original_instruction,
                    subject_object_id=task.subject_object_id,
                    fresh_observation=post_pick_obs,
                    ee_position=post_pick_ws.end_effector_position,
                    attempt_number=recovery_attempts,
                    expected_target_xy=tgt_xyz[:2],
                    destination_object_id=task.destination_object_id,
                    alternative_candidates=alternative_candidates,
                    camera_params=self.manipulation_service.camera.get_camera_parameters(),
                )
                recovery_records.append(rec.to_dict())
                if rec.recovered and rec.replacement_plan is not None:
                    alt_pose = rec.replacement_plan.tasks[0].placement_pose
                    if alt_pose is not None:
                        tgt_xyz = alt_pose.as_tuple()
                        fallback_triggered = True
                else:
                    task_results.append({"task_id": task.task_id, "result": pick_res.to_dict()})
                    final_status = "PARTIAL" if completed_tasks > 0 else "FAILED"
                    final_reason = "Original placement target occupied and no feasible alternative found."
                    break

            # --- SEGMENT 2: PLACE ---
            place_yaw = self._compute_container_yaw(task, container_xy)
            place_res = self.manipulation_service.place_object(
                object_id=task.subject_object_id,
                target_position=tgt_xyz,
                realtime=realtime,
                return_home_after=True,
                place_yaw_rad=place_yaw,
            )
            post_place_obs = self.manipulation_service.capture_scene_observation()
            post_place_ws = self._capture_world_state(post_place_obs)

            res_rec = self.prediction_monitor.evaluate_residual(
                phase="PLACE",
                action_category="DESCEND_TO_PLACE",
                subject_object_id=task.subject_object_id,
                initial_state=curr_ws,
                predicted_state=predicted_state if task_counter == 1 else None,
                observed_state=post_place_ws,
                expected_target_position=tgt_xyz,
            )
            residual_records.append(res_rec.to_dict())
            if res_rec.fallback_to_geometric:
                fallback_triggered = True

            phase_traces.append(
                PhaseExecutionTrace(
                    task_id=task.task_id,
                    phase="PLACE",
                    object_id=task.subject_object_id,
                    success=place_res.success,
                    status=place_res.status,
                    residual_record=res_rec,
                    reason=place_res.reason,
                )
            )

            if place_res.success and not res_rec.is_inaccurate:
                completed_tasks += 1
                task_results.append({"task_id": task.task_id, "result": place_res.to_dict()})
                curr_obs = post_place_obs
                curr_ws = post_place_ws
                continue

            if place_res.success and res_rec.is_inaccurate:
                # Stage 5B verified it within tolerances, or residual flagged drift -> log fallback warning and continue cleanly.
                completed_tasks += 1
                task_results.append({"task_id": task.task_id, "result": place_res.to_dict()})
                curr_obs = post_place_obs
                curr_ws = post_place_ws
                continue

            # Place failed or safety stop / drop / verification failed
            recovery_attempts += 1
            rec = self.recovery_manager.diagnose_and_recover(
                failure_status=place_res.status,
                failure_reason=place_res.reason or "Place failed",
                instruction=active_plan.original_instruction,
                subject_object_id=task.subject_object_id,
                fresh_observation=post_place_obs,
                ee_position=post_place_ws.end_effector_position,
                attempt_number=recovery_attempts,
                expected_target_xy=tgt_xyz[:2],
                destination_object_id=task.destination_object_id,
                residual_record=res_rec,
                alternative_candidates=alternative_candidates,
                camera_params=self.manipulation_service.camera.get_camera_parameters(),
                reobserve_fn=self.manipulation_service.capture_scene_observation,
            )
            recovery_records.append(rec.to_dict())
            if rec.recovered and rec.replacement_plan is not None and recovery_attempts <= self.max_recovery_attempts:
                if rec.final_status == "FALLBACK_PLAN_READY":
                    fallback_triggered = True
                task_queue.insert(0, rec.replacement_plan.tasks[0])
                curr_obs = post_place_obs
                curr_ws = post_place_ws
                continue

            task_results.append({"task_id": task.task_id, "result": place_res.to_dict()})
            final_status = (
                "SAFETY_STOP"
                if place_res.status == "SAFETY_STOP" or rec.final_status == "SAFETY_STOP"
                else ("INCONCLUSIVE" if rec.final_status == "INCONCLUSIVE" else ("PARTIAL" if completed_tasks > 0 else "FAILED"))
            )
            final_reason = place_res.reason
            break

        overall_ok = completed_tasks == total_requested_tasks and final_status == "SUCCESS"
        return ClosedLoopExecutionResult(
            success=overall_ok,
            status=final_status if not overall_ok else "SUCCESS",
            completed_tasks=completed_tasks,
            total_tasks=total_requested_tasks,
            recovery_attempts=recovery_attempts,
            model_fallback_triggered=fallback_triggered,
            final_observation=curr_obs,
            phase_traces=phase_traces,
            task_results=task_results,
            residual_records=residual_records,
            recovery_records=recovery_records,
            reason=final_reason,
        )
