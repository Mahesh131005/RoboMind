"""Geometric, collision, and safety feasibility checks for Stage 4 ActionPlans."""

from __future__ import annotations

import math

from language.schemas import SpatialRelation
from perception.scene_understanding import ObjectDetection, SceneObservation
from planning.geometry import (
    BoundingBox2D,
    PlanningConfig,
    is_within_robot_reach_approx,
    is_within_tabletop_workspace,
)
from planning.schemas import (
    IK_NOT_VERIFIED_LABEL,
    FeasibilityResult,
    FeasibilitySeverity,
    ManipulationTask,
)


def _intersection_area(a: BoundingBox2D, b: BoundingBox2D) -> float:
    dx = max(0.0, min(a.max_x, b.max_x) - max(a.min_x, b.min_x))
    dy = max(0.0, min(a.max_y, b.max_y) - max(a.min_y, b.min_y))
    return dx * dy


class FeasibilityChecker:
    """Runs geometric, workspace, support, and collision feasibility checks on planned tasks."""

    def __init__(self, config: PlanningConfig) -> None:
        self.config = config

    def evaluate_tasks(
        self,
        tasks: list[ManipulationTask],
        scene_observation: SceneObservation,
    ) -> list[FeasibilityResult]:
        """Run all Stage 4 geometric and safety checks, marking IK as NOT_YET_VERIFIED."""
        checks: list[FeasibilityResult] = []
        if not tasks:
            checks.append(
                FeasibilityResult(
                    check_name="non_empty_tasks",
                    passed=False,
                    severity=FeasibilitySeverity.ERROR,
                    message="Plan contains zero manipulation tasks.",
                )
            )
            return checks

        by_id: dict[str, ObjectDetection] = {obj.object_id: obj for obj in scene_observation.objects}
        cube_size = self.config.environment.cube_size_m
        half_cube = 0.5 * cube_size
        moved_ids = {t.subject_object_id for t in tasks}

        # Stationary objects that are never moved by any task in this plan.
        stationary_boxes: dict[str, BoundingBox2D] = {}
        for obj in scene_observation.objects:
            if obj.object_id in moved_ids:
                continue
            ox, oy, _ = obj.position_world
            if obj.category.lower() == "container":
                cont = self.config.environment.container
                hx = 0.5 * cont.interior_width_m + cont.wall_thickness_m
                hy = 0.5 * cont.interior_depth_m + cont.wall_thickness_m
                stationary_boxes[obj.object_id] = BoundingBox2D.from_center(ox, oy, hx, hy)
            else:
                stationary_boxes[obj.object_id] = BoundingBox2D.from_center(ox, oy, half_cube, half_cube)

        placed_boxes: list[tuple[str, BoundingBox2D, SpatialRelation | None]] = []

        all_subjects_valid = True
        all_no_self = True
        all_finite = True
        all_workspace_ok = True
        all_heights_ok = True
        all_reach_ok = True
        all_collision_ok = True
        container_fit_checked = False
        container_fit_ok = True
        stacking_checked = False
        stacking_ok = True

        for task in tasks:
            subj = by_id.get(task.subject_object_id)
            if subj is None or subj.category.lower() == "container":
                all_subjects_valid = False

            if task.destination_object_id is not None and task.subject_object_id == task.destination_object_id:
                all_no_self = False

            # Pick pose checks.
            px, py, pz = task.pick_pose.as_tuple()
            if not (math.isfinite(px) and math.isfinite(py) and math.isfinite(pz)):
                all_finite = False
            elif not is_within_tabletop_workspace(px, py, half_cube, self.config.environment):
                all_workspace_ok = False
            elif not is_within_robot_reach_approx(px, py, pz, self.config.robot):
                all_reach_ok = False

            if task.placement_pose is None:
                continue

            tx, ty, tz = task.placement_pose.as_tuple()
            if not (math.isfinite(tx) and math.isfinite(ty) and math.isfinite(tz)):
                all_finite = False
                continue

            if not is_within_tabletop_workspace(tx, ty, half_cube, self.config.environment):
                all_workspace_ok = False

            min_valid_z = self.config.environment.table_top_z + half_cube - 1e-4
            if tz < min_valid_z or tz > self.config.robot.max_workspace_z_m:
                all_heights_ok = False

            if not is_within_robot_reach_approx(tx, ty, tz, self.config.robot):
                all_reach_ok = False

            place_box = BoundingBox2D.from_center(tx, ty, half_cube, half_cube)

            # Relation-specific checks.
            if task.spatial_relation == SpatialRelation.INSIDE:
                container_fit_checked = True
                cont_obj = by_id.get(task.destination_object_id or "")
                if cont_obj is None:
                    container_fit_ok = False
                else:
                    cx, cy, _ = cont_obj.position_world
                    cont_cfg = self.config.environment.container
                    interior = BoundingBox2D.from_center(
                        cx, cy, 0.5 * cont_cfg.interior_width_m, 0.5 * cont_cfg.interior_depth_m
                    )
                    if not interior.contains_box(place_box, margin=cont_cfg.wall_clearance_m - 1e-4):
                        container_fit_ok = False

            elif task.spatial_relation == SpatialRelation.ON:
                stacking_checked = True
                ref_obj = by_id.get(task.destination_object_id or "")
                if ref_obj is None:
                    stacking_ok = False
                else:
                    rx, ry, _ = ref_obj.position_world
                    ref_box = BoundingBox2D.from_center(rx, ry, half_cube, half_cube)
                    ratio = _intersection_area(place_box, ref_box) / max(1e-9, cube_size * cube_size)
                    if ratio < self.config.spatial.min_stack_support_ratio:
                        stacking_ok = False

            # Collision check against stationary objects (excluding container when INSIDE, or target when ON).
            clearance = self.config.spatial.collision_clearance_m
            for sid, sbox in stationary_boxes.items():
                if task.spatial_relation == SpatialRelation.INSIDE and sid == task.destination_object_id:
                    continue
                if task.spatial_relation == SpatialRelation.ON and sid == task.destination_object_id:
                    continue
                if place_box.overlaps(sbox, clearance=clearance):
                    all_collision_ok = False

            # Multi-placement overlap check across tasks in the plan.
            for prev_id, prev_box, prev_rel in placed_boxes:
                if task.spatial_relation == SpatialRelation.ON and prev_id == task.destination_object_id:
                    continue
                if prev_rel == SpatialRelation.ON and prev_id == task.subject_object_id:
                    continue
                if place_box.overlaps(prev_box, clearance=clearance):
                    all_collision_ok = False

            placed_boxes.append((task.subject_object_id, place_box, task.spatial_relation))

        checks.extend(
            [
                FeasibilityResult(
                    check_name="valid_subject_objects",
                    passed=all_subjects_valid,
                    severity=FeasibilitySeverity.INFO if all_subjects_valid else FeasibilitySeverity.ERROR,
                    message=(
                        "All subject objects exist in SceneObservation and are movable."
                        if all_subjects_valid
                        else "Invalid or non-movable subject object detected."
                    ),
                ),
                FeasibilityResult(
                    check_name="non_self_placement",
                    passed=all_no_self,
                    severity=FeasibilitySeverity.INFO if all_no_self else FeasibilitySeverity.ERROR,
                    message=(
                        "No subject object targets itself."
                        if all_no_self
                        else "Self-referential subject and destination detected."
                    ),
                ),
                FeasibilityResult(
                    check_name="finite_coordinates",
                    passed=all_finite,
                    severity=FeasibilitySeverity.INFO if all_finite else FeasibilitySeverity.ERROR,
                    message=(
                        "All pick and placement coordinates are finite."
                        if all_finite
                        else "Non-finite coordinate detected in poses."
                    ),
                ),
                FeasibilityResult(
                    check_name="tabletop_workspace_bounds",
                    passed=all_workspace_ok,
                    severity=FeasibilitySeverity.INFO if all_workspace_ok else FeasibilitySeverity.ERROR,
                    message=(
                        "All poses lie within usable tabletop workspace boundaries."
                        if all_workspace_ok
                        else "One or more poses exceed usable tabletop workspace bounds."
                    ),
                ),
                FeasibilityResult(
                    check_name="target_height_valid",
                    passed=all_heights_ok,
                    severity=FeasibilitySeverity.INFO if all_heights_ok else FeasibilitySeverity.ERROR,
                    message=(
                        "All placement heights clear the tabletop surface."
                        if all_heights_ok
                        else "Placement height is below table surface or above workspace ceiling."
                    ),
                ),
                FeasibilityResult(
                    check_name="collision_free_placement",
                    passed=all_collision_ok,
                    severity=FeasibilitySeverity.INFO if all_collision_ok else FeasibilitySeverity.ERROR,
                    message=(
                        "Planned placements do not overlap stationary objects or other reserved slots."
                        if all_collision_ok
                        else "Collision or slot overlap detected in planned placements."
                    ),
                ),
                FeasibilityResult(
                    check_name="geometric_reach_approx",
                    passed=all_reach_ok,
                    severity=FeasibilitySeverity.INFO if all_reach_ok else FeasibilitySeverity.ERROR,
                    message=(
                        "Poses fall within conservative radial workspace approximation."
                        if all_reach_ok
                        else "Pose lies outside conservative robot radial reach bounds."
                    ),
                ),
            ]
        )

        if container_fit_checked:
            checks.append(
                FeasibilityResult(
                    check_name="container_interior_fit",
                    passed=container_fit_ok,
                    severity=FeasibilitySeverity.INFO if container_fit_ok else FeasibilitySeverity.ERROR,
                    message=(
                        "All container placements fit completely inside interior walls with clearance."
                        if container_fit_ok
                        else "Placement exceeds container interior bounds or wall clearance."
                    ),
                )
            )

        if stacking_checked:
            checks.append(
                FeasibilityResult(
                    check_name="stacking_support_area",
                    passed=stacking_ok,
                    severity=FeasibilitySeverity.INFO if stacking_ok else FeasibilitySeverity.ERROR,
                    message=(
                        "Stacked placement meets minimum support-surface overlap ratio."
                        if stacking_ok
                        else "Stacked placement lacks sufficient support surface."
                    ),
                )
            )

        # Always explicitly flag IK reachability as NOT_YET_VERIFIED in Stage 4.
        checks.append(
            FeasibilityResult(
                check_name="ik_reachability",
                passed=True,
                severity=FeasibilitySeverity.WARNING,
                message=(
                    f"{IK_NOT_VERIFIED_LABEL}: Only geometric workspace bounds were verified in Stage 4; "
                    "inverse kinematics and collision-free trajectory execution will be checked in Stage 5."
                ),
            )
        )
        return checks
