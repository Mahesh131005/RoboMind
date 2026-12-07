"""High-level Stage 4 PlanningService orchestrating selection, placement, tasks, and checks."""

from __future__ import annotations

import logging
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from language.schemas import ActionType, DestinationType, ParseResult, ParseStatus
from perception.camera import CameraParameters
from perception.scene_understanding import ObjectDetection, SceneObservation
from planning.constraints import FeasibilityChecker
from planning.geometry import PlanningConfig, validate_finite_coords
from planning.object_selector import select_objects
from planning.placement_planner import PlacementPlanner
from planning.schemas import (
    IK_NOT_VERIFIED_LABEL,
    PLAN_SCHEMA_VERSION,
    ActionPlan,
    FeasibilityResult,
    FeasibilitySeverity,
    PlanningStatus,
)
from planning.task_planner import TaskPlanner

logger = logging.getLogger("robomind.planning.planning_service")


@dataclass(frozen=True)
class RobotPlanningState:
    """Robot state information supplied to the Stage 4 planner (no cube ground truth)."""

    end_effector_position: tuple[float, float, float]
    base_rotation_world: np.ndarray | None = None
    camera_params: CameraParameters | None = None


def _extract_robot_state(robot_state: Any) -> RobotPlanningState:
    if isinstance(robot_state, RobotPlanningState):
        validate_finite_coords(robot_state.end_effector_position, "end_effector_position")
        return robot_state

    if isinstance(robot_state, dict):
        ee = validate_finite_coords(robot_state["end_effector_position"], "end_effector_position")
        return RobotPlanningState(
            end_effector_position=(float(ee[0]), float(ee[1]), float(ee[2])),
            base_rotation_world=robot_state.get("base_rotation_world"),
            camera_params=robot_state.get("camera_params"),
        )

    if hasattr(robot_state, "hand_position"):
        ee = validate_finite_coords(robot_state.hand_position, "hand_position")
        return RobotPlanningState(
            end_effector_position=(float(ee[0]), float(ee[1]), float(ee[2]))
        )

    if isinstance(robot_state, (Sequence, np.ndarray)):
        ee = validate_finite_coords(robot_state, "end_effector_position")
        return RobotPlanningState(
            end_effector_position=(float(ee[0]), float(ee[1]), float(ee[2]))
        )

    raise TypeError(f"Unsupported robot_state input type: {type(robot_state)!r}")


def _resolve_planning_config(environment_config: PlanningConfig | Path | str | None) -> PlanningConfig:
    if isinstance(environment_config, PlanningConfig):
        return environment_config
    if environment_config is not None:
        return PlanningConfig.from_json(environment_config)
    return PlanningConfig.from_json()


class PlanningService:
    """Orchestrates Stage 4 task planning strictly from perception and NLU outputs."""

    def __init__(self, config: PlanningConfig | None = None) -> None:
        self.config: PlanningConfig = config or PlanningConfig.from_json()

    def create_plan(
        self,
        parse_result: ParseResult,
        scene_observation: SceneObservation | None,
        robot_state: Any,
        environment_config: PlanningConfig | Path | str | None = None,
    ) -> ActionPlan:
        """Convert a Stage 3 ParseResult and Stage 2 SceneObservation into an ActionPlan."""
        t_start = time.perf_counter()
        active_cfg = _resolve_planning_config(environment_config) if environment_config is not None else self.config
        plan_id = f"plan_{uuid.uuid4().hex[:8]}"

        orig_instruction = (
            parse_result.intent.original_instruction
            if parse_result.intent is not None
            else ""
        )

        def fail_plan(
            status: PlanningStatus,
            message: str,
            warnings: list[str] | None = None,
            checks: list[FeasibilityResult] | None = None,
        ) -> ActionPlan:
            elapsed_ms = (time.perf_counter() - t_start) * 1000.0
            warn_list = list(warnings or [])
            if message not in warn_list:
                warn_list.append(message)
            return ActionPlan(
                plan_id=plan_id,
                schema_version=PLAN_SCHEMA_VERSION,
                status=status,
                original_instruction=orig_instruction,
                selected_objects=[],
                tasks=[],
                ordered_actions=[],
                total_step_count=0,
                planning_time_ms=elapsed_ms,
                warnings=warn_list,
                feasibility_checks=checks
                or [
                    FeasibilityResult(
                        check_name="plan_input_validation",
                        passed=False,
                        severity=FeasibilitySeverity.ERROR,
                        message=message,
                    )
                ],
                ik_reachability=IK_NOT_VERIFIED_LABEL,
            )

        # 1. Validate ParseResult.
        if parse_result.status != ParseStatus.SUCCESS or parse_result.intent is None:
            mapped_status = (
                PlanningStatus.AMBIGUOUS
                if parse_result.status == ParseStatus.AMBIGUOUS
                else PlanningStatus.INVALID
            )
            msg = (
                parse_result.clarification_message
                or parse_result.error_message
                or f"Cannot plan from ParseResult with status {parse_result.status.value}."
            )
            return fail_plan(mapped_status, msg, warnings=list(parse_result.warnings))

        intent = parse_result.intent

        # 2. Validate SceneObservation & robot state.
        if scene_observation is None or not scene_observation.objects:
            return fail_plan(
                PlanningStatus.INVALID,
                "SceneObservation is missing or contains no detected objects.",
                warnings=list(intent.warnings),
            )

        try:
            rob_state = _extract_robot_state(robot_state)
        except Exception as exc:
            return fail_plan(PlanningStatus.INVALID, f"Invalid robot_state: {exc}")

        # 3. Select subject object(s) strictly from SceneObservation (excluding container).
        subj_sel = select_objects(
            selector=intent.subject,
            scene_observation=scene_observation,
            end_effector_position=rob_state.end_effector_position,
            exclude_container=True,
        )
        if subj_sel.status != PlanningStatus.SUCCESS or not subj_sel.selected_objects:
            msg = (
                subj_sel.clarification_message
                or subj_sel.error_message
                or "Subject object selection failed."
            )
            return fail_plan(subj_sel.status, msg, warnings=list(intent.warnings))

        selected_subjects = subj_sel.selected_objects

        # 4. Resolve destination reference object if applicable.
        dest_obj: ObjectDetection | None = None
        if intent.action == ActionType.MOVE_OBJECT:
            if intent.destination is None:
                return fail_plan(PlanningStatus.INVALID, "MOVE_OBJECT intent lacks destination.")

            if intent.destination.destination_type in (
                DestinationType.OBJECT,
                DestinationType.CONTAINER,
            ):
                if intent.destination.target_selector is None:
                    return fail_plan(
                        PlanningStatus.INVALID,
                        "Destination requires target_selector.",
                    )
                dest_sel = select_objects(
                    selector=intent.destination.target_selector,
                    scene_observation=scene_observation,
                    end_effector_position=rob_state.end_effector_position,
                    exclude_container=False,
                )
                if dest_sel.status != PlanningStatus.SUCCESS or len(dest_sel.selected_objects) != 1:
                    msg = (
                        dest_sel.clarification_message
                        or dest_sel.error_message
                        or "Destination object selection failed."
                    )
                    return fail_plan(dest_sel.status, msg, warnings=list(intent.warnings))
                dest_obj = dest_sel.selected_objects[0]

                if any(s.object_id == dest_obj.object_id for s in selected_subjects):
                    return fail_plan(
                        PlanningStatus.INVALID,
                        f"Self-referential placement rejected: {dest_obj.object_id!r} cannot target itself.",
                    )

        # 5-6. Compute collision-free pick and placement coordinates.
        placement_planner = PlacementPlanner(active_cfg)
        placements, place_status, place_err = placement_planner.plan_placements(
            subjects=selected_subjects,
            destination=intent.destination,
            destination_object=dest_obj,
            scene_observation=scene_observation,
            camera_params=rob_state.camera_params,
            robot_rotation_world=rob_state.base_rotation_world,
        )
        if place_status != PlanningStatus.SUCCESS:
            return fail_plan(
                place_status,
                place_err or "Failed to compute feasible placement.",
                warnings=list(intent.warnings),
            )

        # 7. Generate ordered manipulation tasks & primitives.
        task_planner = TaskPlanner(active_cfg)
        tasks, ordered_actions = task_planner.build_tasks(intent.action, placements)

        # 8. Run geometric & safety feasibility checks.
        checker = FeasibilityChecker(active_cfg)
        checks = checker.evaluate_tasks(tasks, scene_observation)
        failed_errors = [c for c in checks if not c.passed and c.severity == FeasibilitySeverity.ERROR]

        final_status = PlanningStatus.SUCCESS if not failed_errors else PlanningStatus.INFEASIBLE
        warnings = list(intent.warnings)
        for c in failed_errors:
            warnings.append(f"{c.check_name}: {c.message}")
        ik_note = "IK reachability is NOT_YET_VERIFIED in Stage 4 (deferred to Stage 5)."
        if ik_note not in warnings:
            warnings.append(ik_note)

        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        return ActionPlan(
            plan_id=plan_id,
            schema_version=PLAN_SCHEMA_VERSION,
            status=final_status,
            original_instruction=orig_instruction,
            selected_objects=[s.object_id for s in selected_subjects],
            tasks=tasks,
            ordered_actions=ordered_actions,
            total_step_count=len(ordered_actions),
            planning_time_ms=elapsed_ms,
            warnings=warnings,
            feasibility_checks=checks,
            ik_reachability=IK_NOT_VERIFIED_LABEL,
        )


def create_plan(
    parse_result: ParseResult,
    scene_observation: SceneObservation | None,
    robot_state: Any,
    environment_config: PlanningConfig | Path | str | None = None,
) -> ActionPlan:
    """Convenience functional entrypoint matching the Stage 4 service contract."""
    cfg = _resolve_planning_config(environment_config) if environment_config is not None else None
    service = PlanningService(config=cfg)
    return service.create_plan(
        parse_result=parse_result,
        scene_observation=scene_observation,
        robot_state=robot_state,
        environment_config=environment_config,
    )
