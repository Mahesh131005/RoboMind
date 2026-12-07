"""Spatial reasoning converting semantic relations into world 3D placement coordinates."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from language.schemas import (
    DestinationSpec,
    DestinationType,
    ReferenceFrame,
    RelativeDirection,
    SpatialRelation,
)
from perception.camera import CameraParameters
from perception.scene_understanding import ObjectDetection
from planning.geometry import (
    BoundingBox2D,
    PlanningConfig,
    direction_to_world_vector,
    is_within_robot_reach_approx,
    is_within_tabletop_workspace,
)
from planning.schemas import PlanningStatus


_RELATION_TO_DIRECTION: dict[SpatialRelation, RelativeDirection] = {
    SpatialRelation.LEFT_OF: RelativeDirection.LEFT,
    SpatialRelation.RIGHT_OF: RelativeDirection.RIGHT,
    SpatialRelation.FRONT_OF: RelativeDirection.FRONT,
    SpatialRelation.BEHIND: RelativeDirection.BEHIND,
}


@dataclass(frozen=True)
class SpatialTargetResult:
    """Computed 3D destination coordinate for a spatial relation or relative move."""

    status: PlanningStatus
    position_world: tuple[float, float, float] | None = None
    reference_object_id: str | None = None
    error_message: str | None = None
    warnings: list[str] = field(default_factory=list)


def _is_candidate_clear(
    x: float,
    y: float,
    half_extent: float,
    occupied_boxes: list[BoundingBox2D],
    config: PlanningConfig,
) -> bool:
    if not is_within_tabletop_workspace(x, y, half_extent, config.environment):
        return False
    z_table_center = config.environment.table_top_z + half_extent
    if not is_within_robot_reach_approx(x, y, z_table_center, config.robot):
        return False

    cand_box = BoundingBox2D.from_center(x, y, half_extent, half_extent)
    clearance = config.spatial.collision_clearance_m
    return not any(cand_box.overlaps(occ, clearance=clearance) for occ in occupied_boxes)


def compute_relative_position_target(
    subject: ObjectDetection,
    direction: RelativeDirection,
    reference_frame: ReferenceFrame,
    config: PlanningConfig,
    occupied_boxes: list[BoundingBox2D],
    camera_params: CameraParameters | None = None,
    robot_rotation_world: np.ndarray | None = None,
) -> SpatialTargetResult:
    """Compute destination coordinate for a relative displacement from ``subject``."""
    unit_vec = direction_to_world_vector(
        direction=direction,
        reference_frame=reference_frame,
        camera_params=camera_params,
        robot_rotation_world=robot_rotation_world,
    )

    sx, sy, sz = subject.position_world
    half_cube = 0.5 * config.environment.cube_size_m

    if direction in (RelativeDirection.UP, RelativeDirection.DOWN):
        step = config.spatial.vertical_step_distance_m
        target = np.array([sx, sy, sz], dtype=np.float64) + step * unit_vec
        target[2] = max(config.environment.table_top_z + half_cube, float(target[2]))
    else:
        step = config.spatial.relative_step_distance_m
        target = np.array([sx, sy, config.environment.table_top_z + half_cube], dtype=np.float64) + step * unit_vec

    tx, ty, tz = float(target[0]), float(target[1]), float(target[2])
    if not _is_candidate_clear(tx, ty, half_cube, occupied_boxes, config):
        return SpatialTargetResult(
            status=PlanningStatus.INFEASIBLE,
            error_message=(
                f"Relative move {direction.value} from {subject.object_id} to ({tx:.3f}, {ty:.3f}, {tz:.3f}) "
                "is blocked by another object or outside workspace bounds."
            ),
        )

    return SpatialTargetResult(
        status=PlanningStatus.SUCCESS,
        position_world=(tx, ty, tz),
        reference_object_id=None,
    )


def compute_object_relation_target(
    subject: ObjectDetection,
    reference: ObjectDetection,
    relation: SpatialRelation,
    reference_frame: ReferenceFrame,
    config: PlanningConfig,
    occupied_boxes: list[BoundingBox2D],
    camera_params: CameraParameters | None = None,
    robot_rotation_world: np.ndarray | None = None,
) -> SpatialTargetResult:
    """Compute destination world coordinates relative to a ``reference`` object."""
    cube_size = config.environment.cube_size_m
    half_cube = 0.5 * cube_size
    rx, ry, rz = reference.position_world
    table_cube_z = config.environment.table_top_z + half_cube

    if relation == SpatialRelation.ON:
        # Stack directly above reference object's top surface.
        if reference.category.lower() == "container":
            return SpatialTargetResult(
                status=PlanningStatus.INVALID,
                error_message="Cannot stack onto container top edges; use INSIDE for container placement.",
            )
        ref_top_z = rz + half_cube
        target_z = ref_top_z + half_cube
        if not is_within_tabletop_workspace(rx, ry, half_cube, config.environment):
            return SpatialTargetResult(
                status=PlanningStatus.INFEASIBLE,
                error_message=f"Stacking location over {reference.object_id} is outside usable workspace.",
            )
        return SpatialTargetResult(
            status=PlanningStatus.SUCCESS,
            position_world=(float(rx), float(ry), float(target_z)),
            reference_object_id=reference.object_id,
        )

    offset = cube_size + config.spatial.next_to_clearance_m

    if relation in _RELATION_TO_DIRECTION:
        direction = _RELATION_TO_DIRECTION[relation]
        unit_vec = direction_to_world_vector(
            direction=direction,
            reference_frame=reference_frame,
            camera_params=camera_params,
            robot_rotation_world=robot_rotation_world,
        )
        tx = float(rx + offset * unit_vec[0])
        ty = float(ry + offset * unit_vec[1])
        if not _is_candidate_clear(tx, ty, half_cube, occupied_boxes, config):
            return SpatialTargetResult(
                status=PlanningStatus.INFEASIBLE,
                error_message=(
                    f"Placement {relation.value} {reference.object_id} at ({tx:.3f}, {ty:.3f}) "
                    "overlaps an occupied region or exceeds workspace limits."
                ),
            )
        return SpatialTargetResult(
            status=PlanningStatus.SUCCESS,
            position_world=(tx, ty, float(table_cube_z)),
            reference_object_id=reference.object_id,
        )

    if relation == SpatialRelation.NEXT_TO:
        # Evaluate candidate directions in deterministic configured order.
        for dir_name in config.spatial.candidate_direction_order:
            direction = RelativeDirection(dir_name)
            unit_vec = direction_to_world_vector(
                direction=direction,
                reference_frame=reference_frame,
                camera_params=camera_params,
                robot_rotation_world=robot_rotation_world,
            )
            tx = float(rx + offset * unit_vec[0])
            ty = float(ry + offset * unit_vec[1])
            if _is_candidate_clear(tx, ty, half_cube, occupied_boxes, config):
                return SpatialTargetResult(
                    status=PlanningStatus.SUCCESS,
                    position_world=(tx, ty, float(table_cube_z)),
                    reference_object_id=reference.object_id,
                )

        return SpatialTargetResult(
            status=PlanningStatus.INFEASIBLE,
            error_message=f"No collision-free NEXT_TO slot available around {reference.object_id}.",
        )

    return SpatialTargetResult(
        status=PlanningStatus.INVALID,
        error_message=f"Unsupported object spatial relation: {relation!r}.",
    )


def resolve_spatial_destination(
    subject: ObjectDetection,
    destination: DestinationSpec,
    reference_object: ObjectDetection | None,
    config: PlanningConfig,
    occupied_boxes: list[BoundingBox2D],
    camera_params: CameraParameters | None = None,
    robot_rotation_world: np.ndarray | None = None,
) -> SpatialTargetResult:
    """Dispatch spatial destination calculation for OBJECT or RELATIVE_POSITION."""
    if destination.destination_type == DestinationType.RELATIVE_POSITION:
        if destination.relative_direction is None:
            return SpatialTargetResult(
                status=PlanningStatus.INVALID,
                error_message="Missing relative_direction for RELATIVE_POSITION destination.",
            )
        return compute_relative_position_target(
            subject=subject,
            direction=destination.relative_direction,
            reference_frame=destination.reference_frame,
            config=config,
            occupied_boxes=occupied_boxes,
            camera_params=camera_params,
            robot_rotation_world=robot_rotation_world,
        )

    if destination.destination_type == DestinationType.OBJECT:
        if reference_object is None or destination.spatial_relation is None:
            return SpatialTargetResult(
                status=PlanningStatus.INVALID,
                error_message="OBJECT destination requires both reference_object and spatial_relation.",
            )
        return compute_object_relation_target(
            subject=subject,
            reference=reference_object,
            relation=destination.spatial_relation,
            reference_frame=destination.reference_frame,
            config=config,
            occupied_boxes=occupied_boxes,
            camera_params=camera_params,
            robot_rotation_world=robot_rotation_world,
        )

    return SpatialTargetResult(
        status=PlanningStatus.INVALID,
        error_message=f"Destination type {destination.destination_type!r} must be handled by ContainerSlotAllocator.",
    )
