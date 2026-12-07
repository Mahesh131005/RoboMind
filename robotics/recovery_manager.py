"""Stage 7 bounded intelligent recovery manager for closed-loop manipulation."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Sequence

import numpy as np

from language import CommandService, ParseStatus
from perception.camera import CameraParameters
from perception.scene_understanding import ObjectDetection, SceneObservation
from planning.candidate_generator import CandidateGenerator, CandidatePlan
from planning.geometry import BoundingBox2D, PlanningConfig
from planning.planning_service import RobotPlanningState, create_plan
from planning.schemas import ActionPlan, PlanningStatus
from world_model.prediction_monitor import PredictionResidualRecord

logger = logging.getLogger("robomind.robotics.recovery_manager")


class RecoveryScenario(str, Enum):
    """Supported Stage 7 failure and anomaly scenarios."""

    OBJECT_DISPLACED = "OBJECT_DISPLACED"
    TARGET_OCCUPIED = "TARGET_OCCUPIED"
    HIGH_PREDICTION_RESIDUAL = "HIGH_PREDICTION_RESIDUAL"
    GRASP_FAILED = "GRASP_FAILED"
    OBJECT_DROPPED = "OBJECT_DROPPED"
    UNEXPECTED_COLLISION = "UNEXPECTED_COLLISION"
    OBJECT_OCCLUDED = "OBJECT_OCCLUDED"


class RecoveryAction(str, Enum):
    """Structured recovery actions selected by ``RecoveryManager``."""

    REOBSERVE_AND_REPLAN = "REOBSERVE_AND_REPLAN"
    SELECT_ALTERNATIVE_CANDIDATE = "SELECT_ALTERNATIVE_CANDIDATE"
    GEOMETRIC_FALLBACK_REPLAN = "GEOMETRIC_FALLBACK_REPLAN"
    BOUNDED_GRASP_RETRY = "BOUNDED_GRASP_RETRY"
    SAFE_STOP_REPLAN_IF_VISIBLE = "SAFE_STOP_REPLAN_IF_VISIBLE"
    SAFETY_STOP_HALT = "SAFETY_STOP_HALT"
    WAIT_OR_INCONCLUSIVE = "WAIT_OR_INCONCLUSIVE"


@dataclass(frozen=True)
class RecoveryResult:
    """Structured outcome of a Stage 7 bounded recovery evaluation."""

    recovered: bool
    original_failure: str
    diagnosis: RecoveryScenario
    selected_recovery_action: RecoveryAction
    num_attempts: int
    final_status: str  # RECOVERED_PLAN_READY, FALLBACK_PLAN_READY, SAFETY_STOP, INCONCLUSIVE, RECOVERY_EXHAUSTED
    final_observation: SceneObservation | None
    replacement_plan: ActionPlan | None = None
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "recovered": self.recovered,
            "original_failure": self.original_failure,
            "diagnosis": self.diagnosis.value,
            "selected_recovery_action": self.selected_recovery_action.value,
            "num_attempts": self.num_attempts,
            "final_status": self.final_status,
            "observed_object_count": len(self.final_observation.objects) if self.final_observation else 0,
            "replacement_plan_id": self.replacement_plan.plan_id if self.replacement_plan else None,
            "notes": list(self.notes),
        }


def _find_obj(obs: SceneObservation | None, obj_id: str) -> ObjectDetection | None:
    if obs is None:
        return None
    for o in obs.objects:
        if o.object_id == obj_id:
            return o
    return None


def is_placement_pose_occupied(
    target_xy: tuple[float, float],
    scene_observation: SceneObservation,
    exclude_object_ids: set[str],
    planning_config: PlanningConfig,
) -> bool:
    """Check strictly from Stage 2 perception whether a placement footprint overlaps an obstacle."""
    half = 0.5 * planning_config.environment.cube_size_m
    cand_box = BoundingBox2D.from_center(target_xy[0], target_xy[1], half, half)
    clearance = planning_config.spatial.collision_clearance_m
    for obj in scene_observation.objects:
        if obj.object_id in exclude_object_ids or obj.category.lower() == "container":
            continue
        ox, oy, _ = obj.position_world
        obs_box = BoundingBox2D.from_center(ox, oy, half, half)
        if cand_box.overlaps(obs_box, clearance=clearance):
            return True
    return False


class RecoveryManager:
    """Bounded, safety-preserving recovery coordinator for Stage 7 closed-loop execution."""

    def __init__(
        self,
        command_service: CommandService,
        planning_config: PlanningConfig | None = None,
        max_recovery_attempts: int = 3,
    ) -> None:
        self.command_service = command_service
        self.planning_config = planning_config or PlanningConfig.from_json()
        self.max_recovery_attempts = max(1, int(max_recovery_attempts))
        self.candidate_generator = CandidateGenerator(planning_config=self.planning_config)

    def _replan_geometrically(
        self,
        instruction: str,
        fresh_obs: SceneObservation,
        ee_pos: tuple[float, float, float],
        camera_params: CameraParameters | None = None,
    ) -> ActionPlan | None:
        parse_res = self.command_service.process_instruction(instruction, scene_observation=fresh_obs)
        if parse_res.status != ParseStatus.SUCCESS:
            return None
        plan = create_plan(
            parse_result=parse_res,
            scene_observation=fresh_obs,
            robot_state=RobotPlanningState(ee_pos, camera_params=camera_params),
            environment_config=self.planning_config,
        )
        if plan.status != PlanningStatus.SUCCESS or not plan.tasks:
            return None
        return plan

    def diagnose_and_recover(
        self,
        failure_status: str,
        failure_reason: str,
        instruction: str,
        subject_object_id: str,
        fresh_observation: SceneObservation | None,
        ee_position: tuple[float, float, float],
        attempt_number: int,
        expected_target_xy: tuple[float, float] | None = None,
        destination_object_id: str | None = None,
        residual_record: PredictionResidualRecord | None = None,
        alternative_candidates: Sequence[CandidatePlan] = (),
        camera_params: CameraParameters | None = None,
        reobserve_fn: Callable[[], SceneObservation] | None = None,
    ) -> RecoveryResult:
        """Classify failure/anomaly and propose a safe bounded recovery plan or halt."""
        if attempt_number > self.max_recovery_attempts:
            return RecoveryResult(
                recovered=False,
                original_failure=f"{failure_status}: {failure_reason}",
                diagnosis=RecoveryScenario.GRASP_FAILED,
                selected_recovery_action=RecoveryAction.SAFETY_STOP_HALT,
                num_attempts=attempt_number - 1,
                final_status="RECOVERY_EXHAUSTED",
                final_observation=fresh_observation,
                replacement_plan=None,
                notes=[
                    f"Reached maximum bounded recovery attempts ({self.max_recovery_attempts}); stopping safely."
                ],
            )

        obs = fresh_observation
        if obs is None and reobserve_fn is not None:
            obs = reobserve_fn()

        reason_low = (failure_reason or "").lower()
        status_up = (failure_status or "").upper()

        # F. Unexpected collision or dropped object safety stop
        if "dropped" in reason_low or "lost finger grasp" in reason_low:
            # E. Object dropped mid-air -> halt safely, re-observe, replan ONLY if reliably detected
            obs_recheck = reobserve_fn() if reobserve_fn is not None else obs
            subj_det = _find_obj(obs_recheck, subject_object_id)
            if subj_det is None:
                return RecoveryResult(
                    recovered=False,
                    original_failure=f"{failure_status}: {failure_reason}",
                    diagnosis=RecoveryScenario.OBJECT_DROPPED,
                    selected_recovery_action=RecoveryAction.WAIT_OR_INCONCLUSIVE,
                    num_attempts=attempt_number,
                    final_status="INCONCLUSIVE",
                    final_observation=obs_recheck,
                    notes=["Object dropped and not visible in fresh RGB-D frame; refusing blind retry."],
                )
            replan = self._replan_geometrically(instruction, obs_recheck, ee_position, camera_params)
            if replan is not None:
                return RecoveryResult(
                    recovered=True,
                    original_failure=f"{failure_status}: {failure_reason}",
                    diagnosis=RecoveryScenario.OBJECT_DROPPED,
                    selected_recovery_action=RecoveryAction.SAFE_STOP_REPLAN_IF_VISIBLE,
                    num_attempts=attempt_number,
                    final_status="RECOVERED_PLAN_READY",
                    final_observation=obs_recheck,
                    replacement_plan=replan,
                    notes=[f"Stopped safely after drop; re-localized {subject_object_id} and replanned."],
                )
            return RecoveryResult(
                recovered=False,
                original_failure=f"{failure_status}: {failure_reason}",
                diagnosis=RecoveryScenario.OBJECT_DROPPED,
                selected_recovery_action=RecoveryAction.SAFETY_STOP_HALT,
                num_attempts=attempt_number,
                final_status="SAFETY_STOP",
                final_observation=obs_recheck,
                notes=["Could not produce valid recovery plan after object drop."],
            )

        if status_up == "SAFETY_STOP":
            # Respect Stage 5B SafetyMonitor collision stops: do NOT automatically resume blindly.
            return RecoveryResult(
                recovered=False,
                original_failure=f"{failure_status}: {failure_reason}",
                diagnosis=RecoveryScenario.UNEXPECTED_COLLISION,
                selected_recovery_action=RecoveryAction.SAFETY_STOP_HALT,
                num_attempts=attempt_number,
                final_status="SAFETY_STOP",
                final_observation=obs,
                replacement_plan=None,
                notes=[
                    "Stage 5B SafetyMonitor triggered SAFETY_STOP; halting without automatic resumption "
                    "until operator/fresh safety validation confirms clearance."
                ],
            )

        # G. Occluded / missing object from Stage 2 RGB-D perception (never invent position!)
        if obs is None or _find_obj(obs, subject_object_id) is None or "occluded" in reason_low or "not detected" in reason_low:
            obs_retry = reobserve_fn() if reobserve_fn is not None else obs
            if obs_retry is None or _find_obj(obs_retry, subject_object_id) is None:
                return RecoveryResult(
                    recovered=False,
                    original_failure=f"{failure_status}: {failure_reason}",
                    diagnosis=RecoveryScenario.OBJECT_OCCLUDED,
                    selected_recovery_action=RecoveryAction.WAIT_OR_INCONCLUSIVE,
                    num_attempts=attempt_number,
                    final_status="INCONCLUSIVE",
                    final_observation=obs_retry,
                    replacement_plan=None,
                    notes=[
                        f"{subject_object_id} is occluded/undetected in camera view; returning INCONCLUSIVE "
                        "without fabricating pose."
                    ],
                )
            obs = obs_retry

        # B. Placement target became occupied (from pre-place check or verification failure)
        if expected_target_xy is not None and obs is not None:
            excl = {subject_object_id}
            if destination_object_id and "stack" in reason_low:
                excl.add(destination_object_id)
            if is_placement_pose_occupied(expected_target_xy, obs, {subject_object_id}, self.planning_config):
                # Prefer next feasible ranked alternative candidate, or regenerate geometrically.
                parse_res = self.command_service.process_instruction(instruction, scene_observation=obs)
                fresh_cands = (
                    self.candidate_generator.generate_candidates(
                        parse_res, obs, RobotPlanningState(ee_position, camera_params=camera_params)
                    )
                    if parse_res.status == ParseStatus.SUCCESS
                    else []
                )
                for cand in list(alternative_candidates) + fresh_cands:
                    if cand.primary_placement_pose is None:
                        continue
                    cxy = cand.primary_placement_pose[:2]
                    if not is_placement_pose_occupied(cxy, obs, {subject_object_id}, self.planning_config):
                        if np.linalg.norm(np.array(cxy) - np.array(expected_target_xy)) > 0.01:
                            return RecoveryResult(
                                recovered=True,
                                original_failure=f"{failure_status}: {failure_reason}",
                                diagnosis=RecoveryScenario.TARGET_OCCUPIED,
                                selected_recovery_action=RecoveryAction.SELECT_ALTERNATIVE_CANDIDATE,
                                num_attempts=attempt_number,
                                final_status="RECOVERED_PLAN_READY",
                                final_observation=obs,
                                replacement_plan=cand.action_plan,
                                notes=[f"Original slot occupied; switched to alternative {cand.candidate_id}."],
                            )
                replan = self._replan_geometrically(instruction, obs, ee_position, camera_params)
                if replan is not None:
                    return RecoveryResult(
                        recovered=True,
                        original_failure=f"{failure_status}: {failure_reason}",
                        diagnosis=RecoveryScenario.TARGET_OCCUPIED,
                        selected_recovery_action=RecoveryAction.SELECT_ALTERNATIVE_CANDIDATE,
                        num_attempts=attempt_number,
                        final_status="RECOVERED_PLAN_READY",
                        final_observation=obs,
                        replacement_plan=replan,
                        notes=["Generated collision-free replacement placement around occupied slot."],
                    )

        # C. High world-model prediction error -> fall back cleanly to Stage 4 geometric planner
        if residual_record is not None and residual_record.is_inaccurate:
            replan = self._replan_geometrically(instruction, obs, ee_position, camera_params) if obs else None
            if replan is not None:
                return RecoveryResult(
                    recovered=True,
                    original_failure=f"{failure_status}: {failure_reason}",
                    diagnosis=RecoveryScenario.HIGH_PREDICTION_RESIDUAL,
                    selected_recovery_action=RecoveryAction.GEOMETRIC_FALLBACK_REPLAN,
                    num_attempts=attempt_number,
                    final_status="FALLBACK_PLAN_READY",
                    final_observation=obs,
                    replacement_plan=replan,
                    notes=[
                        f"Prediction residual {residual_record.max_position_residual_m*100:.2f} cm exceeded "
                        "threshold; fell back to Stage 4 geometric planner on fresh RGB-D frame."
                    ],
                )

        # A / D. Object displaced unexpectedly or grasp failed -> re-observe and recompute geometric plan
        if obs is not None:
            replan = self._replan_geometrically(instruction, obs, ee_position, camera_params)
            if replan is not None:
                diag = (
                    RecoveryScenario.GRASP_FAILED
                    if "grasp" in status_up.lower() or "grasp" in reason_low
                    else RecoveryScenario.OBJECT_DISPLACED
                )
                act = (
                    RecoveryAction.BOUNDED_GRASP_RETRY
                    if diag == RecoveryScenario.GRASP_FAILED
                    else RecoveryAction.REOBSERVE_AND_REPLAN
                )
                return RecoveryResult(
                    recovered=True,
                    original_failure=f"{failure_status}: {failure_reason}",
                    diagnosis=diag,
                    selected_recovery_action=act,
                    num_attempts=attempt_number,
                    final_status="RECOVERED_PLAN_READY",
                    final_observation=obs,
                    replacement_plan=replan,
                    notes=[f"Re-observed {subject_object_id} and computed fresh recovery plan (attempt {attempt_number})."],
                )

        return RecoveryResult(
            recovered=False,
            original_failure=f"{failure_status}: {failure_reason}",
            diagnosis=RecoveryScenario.OBJECT_DISPLACED,
            selected_recovery_action=RecoveryAction.WAIT_OR_INCONCLUSIVE,
            num_attempts=attempt_number,
            final_status="INCONCLUSIVE",
            final_observation=obs,
            notes=["Unable to replan from current perception state."],
        )
