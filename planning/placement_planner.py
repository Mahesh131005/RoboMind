"""Placement calculation and collision-free container slot allocation."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from language.schemas import DestinationSpec, DestinationType, ReferenceFrame, SpatialRelation
from perception.camera import CameraParameters
from perception.scene_understanding import ObjectDetection, SceneObservation
from planning.geometry import BoundingBox2D, PlanningConfig
from planning.schemas import OrientationHint, PlanningStatus, Pose3D
from planning.spatial_reasoning import resolve_spatial_destination


@dataclass(frozen=True)
class PlannedPlacement:
    """Computed pick and placement poses for a single object manipulation task."""

    subject_object_id: str
    destination_object_id: str | None
    spatial_relation: SpatialRelation | None
    pick_pose: Pose3D
    placement_pose: Pose3D | None
    status: PlanningStatus
    error_message: str | None = None
    warnings: list[str] = field(default_factory=list)


class ContainerSlotAllocator:
    """Allocates distinct, collision-free interior grid slots inside the container."""

    def __init__(
        self,
        container_center_xy: tuple[float, float],
        config: PlanningConfig,
        existing_occupied_boxes: list[BoundingBox2D] | None = None,
    ) -> None:
        self.container_center_xy = container_center_xy
        self.config = config
        self.cont_cfg = config.environment.container
        self.cube_size = config.environment.cube_size_m
        self.half_cube = 0.5 * self.cube_size

        cx, cy = container_center_xy
        self.interior_box = BoundingBox2D.from_center(
            cx,
            cy,
            0.5 * self.cont_cfg.interior_width_m,
            0.5 * self.cont_cfg.interior_depth_m,
        )
        self._slots: list[tuple[float, float, float]] = self._generate_slots()
        self._reserved_boxes: list[BoundingBox2D] = list(existing_occupied_boxes or [])

    def _generate_slots(self) -> list[tuple[float, float, float]]:
        cx, cy = self.container_center_xy
        half_w = 0.5 * self.cont_cfg.interior_width_m
        half_d = 0.5 * self.cont_cfg.interior_depth_m
        margin = self.cont_cfg.wall_clearance_m + self.half_cube
        spacing = self.cont_cfg.slot_spacing_m
        slot_z = self.cont_cfg.interior_floor_z + self.half_cube

        max_dx = half_w - margin
        max_dy = half_d - margin
        if max_dx < 0.0 or max_dy < 0.0:
            return []

        def axis_offsets(max_half: float) -> list[float]:
            if max_half < 0.0:
                return []
            # Try symmetric multi-slot grid counts along this axis (2, 3, ... or 1).
            n_max = int((2.0 * max_half) // spacing) + 1
            if n_max <= 1:
                return [0.0]
            span = (n_max - 1) * spacing
            start = -0.5 * span
            return [round(start + i * spacing, 5) for i in range(n_max)]

        xs = axis_offsets(max_dx)
        ys = axis_offsets(max_dy)

        slots: list[tuple[float, float, float]] = []
        for dy in ys:
            for dx in xs:
                sx, sy = float(cx + dx), float(cy + dy)
                box = BoundingBox2D.from_center(sx, sy, self.half_cube, self.half_cube)
                if self.interior_box.contains_box(box, margin=self.cont_cfg.wall_clearance_m):
                    slots.append((sx, sy, float(slot_z)))
        return slots

    @property
    def capacity(self) -> int:
        return len(self._slots)

    def allocate_next_slot(self) -> tuple[float, float, float] | None:
        """Reserve and return the next collision-free container interior slot."""
        clearance = self.config.spatial.collision_clearance_m
        for sx, sy, sz in self._slots:
            cand_box = BoundingBox2D.from_center(sx, sy, self.half_cube, self.half_cube)
            if not any(cand_box.overlaps(occ, clearance=clearance) for occ in self._reserved_boxes):
                self._reserved_boxes.append(cand_box)
                return (sx, sy, sz)
        return None


class PlacementPlanner:
    """Computes collision-free pick and placement Pose3D targets for tasks."""

    def __init__(self, config: PlanningConfig) -> None:
        self.config = config

    def object_box(self, obj: ObjectDetection) -> BoundingBox2D:
        """Return the 2D tabletop footprint for a perceived cube or container."""
        ox, oy, _ = obj.position_world
        if obj.category.lower() == "container":
            cont = self.config.environment.container
            half_x = 0.5 * cont.interior_width_m + cont.wall_thickness_m
            half_y = 0.5 * cont.interior_depth_m + cont.wall_thickness_m
            return BoundingBox2D.from_center(ox, oy, half_x, half_y)
        half_cube = 0.5 * self.config.environment.cube_size_m
        return BoundingBox2D.from_center(ox, oy, half_cube, half_cube)

    def plan_placements(
        self,
        subjects: list[ObjectDetection],
        destination: DestinationSpec | None,
        destination_object: ObjectDetection | None,
        scene_observation: SceneObservation,
        camera_params: CameraParameters | None = None,
        robot_rotation_world: np.ndarray | None = None,
    ) -> tuple[list[PlannedPlacement], PlanningStatus, str | None]:
        """Plan pick and placement poses sequentially for all selected subject objects."""
        cube_size = self.config.environment.cube_size_m
        half_cube = 0.5 * cube_size
        subject_ids = {s.object_id for s in subjects}

        # Track footprints of unmoved scene objects (cubes + container outer walls).
        static_other_boxes: list[BoundingBox2D] = [
            self.object_box(obj)
            for obj in scene_observation.objects
            if obj.object_id not in subject_ids
        ]
        # Track cubes that remain unmoved in the initial state until their turn to move.
        pending_subject_boxes: dict[str, BoundingBox2D] = {
            s.object_id: self.object_box(s) for s in subjects
        }
        placed_boxes: list[BoundingBox2D] = []

        slot_allocator: ContainerSlotAllocator | None = None
        if (
            destination is not None
            and destination.destination_type == DestinationType.CONTAINER
            and destination_object is not None
        ):
            cx, cy, _ = destination_object.position_world
            # Any unmoved cube already sitting inside the container blocks that slot.
            container_inner_existing = [
                self.object_box(obj)
                for obj in scene_observation.objects
                if obj.object_id not in subject_ids and obj.category.lower() != "container"
            ]
            slot_allocator = ContainerSlotAllocator(
                container_center_xy=(cx, cy),
                config=self.config,
                existing_occupied_boxes=container_inner_existing,
            )

        placements: list[PlannedPlacement] = []
        for subj in subjects:
            # Remove current subject from pending boxes before computing its destination.
            pending_subject_boxes.pop(subj.object_id, None)

            sx, sy, sz = subj.position_world
            pick_z = max(self.config.environment.table_top_z + half_cube, float(sz))
            pick_pose = Pose3D(
                x=float(sx),
                y=float(sy),
                z=pick_z,
                orientation_hint=OrientationHint(self.config.robot.orientation_hint),
                reference_frame=ReferenceFrame.WORLD,
            )

            if destination is None:
                placements.append(
                    PlannedPlacement(
                        subject_object_id=subj.object_id,
                        destination_object_id=None,
                        spatial_relation=None,
                        pick_pose=pick_pose,
                        placement_pose=None,
                        status=PlanningStatus.SUCCESS,
                    )
                )
                continue

            if destination.destination_type == DestinationType.CONTAINER:
                if slot_allocator is None or destination_object is None:
                    return (
                        [],
                        PlanningStatus.INVALID,
                        "Container destination requires a resolved container object.",
                    )
                slot = slot_allocator.allocate_next_slot()
                if slot is None:
                    return (
                        [],
                        PlanningStatus.INFEASIBLE,
                        f"Container has insufficient interior capacity ({slot_allocator.capacity} slots) "
                        f"for {len(subjects)} requested objects.",
                    )
                place_pose = Pose3D(
                    x=slot[0],
                    y=slot[1],
                    z=slot[2],
                    orientation_hint=OrientationHint(self.config.robot.orientation_hint),
                    reference_frame=ReferenceFrame.WORLD,
                )
                placed_boxes.append(BoundingBox2D.from_center(slot[0], slot[1], half_cube, half_cube))
                placements.append(
                    PlannedPlacement(
                        subject_object_id=subj.object_id,
                        destination_object_id=destination_object.object_id,
                        spatial_relation=destination.spatial_relation,
                        pick_pose=pick_pose,
                        placement_pose=place_pose,
                        status=PlanningStatus.SUCCESS,
                    )
                )
                continue

            # OBJECT or RELATIVE_POSITION placement.
            occupied = (
                list(static_other_boxes)
                + list(pending_subject_boxes.values())
                + list(placed_boxes)
            )
            spatial_res = resolve_spatial_destination(
                subject=subj,
                destination=destination,
                reference_object=destination_object,
                config=self.config,
                occupied_boxes=occupied,
                camera_params=camera_params,
                robot_rotation_world=robot_rotation_world,
            )
            if spatial_res.status != PlanningStatus.SUCCESS or spatial_res.position_world is None:
                return (
                    [],
                    spatial_res.status,
                    spatial_res.error_message or "Could not find feasible placement location.",
                )

            px, py, pz = spatial_res.position_world
            place_pose = Pose3D(
                x=px,
                y=py,
                z=pz,
                orientation_hint=OrientationHint(self.config.robot.orientation_hint),
                reference_frame=ReferenceFrame.WORLD,
            )
            placed_boxes.append(BoundingBox2D.from_center(px, py, half_cube, half_cube))
            placements.append(
                PlannedPlacement(
                    subject_object_id=subj.object_id,
                    destination_object_id=spatial_res.reference_object_id,
                    spatial_relation=destination.spatial_relation,
                    pick_pose=pick_pose,
                    placement_pose=place_pose,
                    status=PlanningStatus.SUCCESS,
                    warnings=list(spatial_res.warnings),
                )
            )

        return placements, PlanningStatus.SUCCESS, None
