"""Stage 7 feasible candidate action plan generator built atop Stage 4 planning."""

from __future__ import annotations

import itertools
import json
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from configs import PathConfig
from language.schemas import (
    ActionType,
    DestinationSpec,
    DestinationType,
    ParseResult,
    ParseStatus,
    RelativeDirection,
    SpatialRelation,
)
from perception.scene_understanding import ObjectDetection, SceneObservation
from planning.constraints import FeasibilityChecker
from planning.geometry import BoundingBox2D, PlanningConfig, direction_to_world_vector, euclidean_distance_3d
from planning.object_selector import select_objects
from planning.placement_planner import ContainerSlotAllocator, PlannedPlacement, PlacementPlanner
from planning.schemas import (
    IK_NOT_VERIFIED_LABEL,
    PLAN_SCHEMA_VERSION,
    ActionPlan,
    FeasibilityResult,
    FeasibilitySeverity,
    OrientationHint,
    PlanningStatus,
    Pose3D,
)
from planning.spatial_reasoning import compute_object_relation_target, compute_relative_position_target
from planning.task_planner import TaskPlanner


@dataclass(frozen=True)
class CandidateGenerationConfig:
    """Configuration controlling multi-candidate geometric generation."""

    max_candidates: int = 8
    next_to_directions: tuple[str, ...] = ("RIGHT", "LEFT", "FRONT", "BEHIND")
    clearance_offset_variants_m: tuple[float, ...] = (0.0, 0.02)
    max_container_slot_candidates: int = 4
    max_multi_object_orderings: int = 4

    @classmethod
    def from_json(cls, config_path: Path | str | None = None) -> CandidateGenerationConfig:
        target = (
            Path(config_path)
            if config_path is not None
            else PathConfig().configs_dir / "stage7_config.json"
        )
        if not target.is_file():
            return cls()
        payload = json.loads(target.read_text(encoding="utf-8"))
        cg = payload.get("candidate_generation", {})
        return cls(
            max_candidates=int(cg.get("max_candidates", 8)),
            next_to_directions=tuple(str(d) for d in cg.get("next_to_directions", ("RIGHT", "LEFT", "FRONT", "BEHIND"))),
            clearance_offset_variants_m=tuple(float(v) for v in cg.get("clearance_offset_variants_m", (0.0, 0.02))),
            max_container_slot_candidates=int(cg.get("max_container_slot_candidates", 4)),
            max_multi_object_orderings=int(cg.get("max_multi_object_orderings", 4)),
        )


@dataclass(frozen=True)
class CandidatePlan:
    """Geometrically feasible candidate ActionPlan with deterministic identity and motion cost."""

    candidate_id: str
    label: str
    strategy: str
    subject_object_id: str
    destination_object_id: str | None
    primary_placement_pose: tuple[float, float, float] | None
    action_plan: ActionPlan
    geometric_feasibility: list[FeasibilityResult]
    is_geometrically_feasible: bool
    estimated_motion_distance_m: float
    complexity_score: float
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "label": self.label,
            "strategy": self.strategy,
            "subject_object_id": self.subject_object_id,
            "destination_object_id": self.destination_object_id,
            "primary_placement_pose": list(self.primary_placement_pose) if self.primary_placement_pose else None,
            "plan_id": self.action_plan.plan_id,
            "is_geometrically_feasible": self.is_geometrically_feasible,
            "estimated_motion_distance_m": round(self.estimated_motion_distance_m, 5),
            "complexity_score": round(self.complexity_score, 4),
            "metadata": dict(self.metadata),
        }


def _estimate_plan_motion_distance(
    ee_start: tuple[float, float, float],
    placements: list[PlannedPlacement],
) -> float:
    total = 0.0
    cur = ee_start
    for pl in placements:
        pk = pl.pick_pose.as_tuple()
        total += euclidean_distance_3d(cur, pk)
        if pl.placement_pose is not None:
            pp = pl.placement_pose.as_tuple()
            total += euclidean_distance_3d(pk, pp) + 0.30  # include vertical lift/retreat allowance
            cur = pp
        else:
            cur = pk
    return float(total)


def _assemble_candidate_plan(
    candidate_id: str,
    label: str,
    strategy: str,
    instruction: str,
    action_type: ActionType,
    placements: list[PlannedPlacement],
    selected_ids: list[str],
    scene_observation: SceneObservation,
    ee_start: tuple[float, float, float],
    planning_cfg: PlanningConfig,
    complexity_score: float,
    metadata: dict[str, Any] | None = None,
) -> CandidatePlan | None:
    task_planner = TaskPlanner(planning_cfg)
    tasks, ordered_actions = task_planner.build_tasks(action_type, placements)
    checker = FeasibilityChecker(planning_cfg)
    checks = checker.evaluate_tasks(tasks, scene_observation)
    failed = [c for c in checks if not c.passed and c.severity == FeasibilitySeverity.ERROR]
    if failed:
        return None

    plan = ActionPlan(
        plan_id=f"plan_{uuid.uuid4().hex[:8]}",
        schema_version=PLAN_SCHEMA_VERSION,
        status=PlanningStatus.SUCCESS,
        original_instruction=instruction,
        selected_objects=list(selected_ids),
        tasks=tasks,
        ordered_actions=ordered_actions,
        total_step_count=len(ordered_actions),
        planning_time_ms=0.0,
        warnings=[],
        feasibility_checks=checks,
        ik_reachability=IK_NOT_VERIFIED_LABEL,
    )
    first_pl = placements[0]
    return CandidatePlan(
        candidate_id=candidate_id,
        label=label,
        strategy=strategy,
        subject_object_id=first_pl.subject_object_id,
        destination_object_id=first_pl.destination_object_id,
        primary_placement_pose=(
            first_pl.placement_pose.as_tuple() if first_pl.placement_pose is not None else None
        ),
        action_plan=plan,
        geometric_feasibility=checks,
        is_geometrically_feasible=True,
        estimated_motion_distance_m=_estimate_plan_motion_distance(ee_start, placements),
        complexity_score=complexity_score,
        metadata=dict(metadata or {}),
    )


class CandidateGenerator:
    """Generates multiple Stage 4 constraint-compliant candidate ActionPlans."""

    def __init__(
        self,
        planning_config: PlanningConfig | None = None,
        config: CandidateGenerationConfig | None = None,
    ) -> None:
        self.planning_config = planning_config or PlanningConfig.from_json()
        self.config = config or CandidateGenerationConfig.from_json()

    def generate_candidates(
        self,
        parse_result: ParseResult,
        scene_observation: SceneObservation,
        robot_state: Any,
    ) -> list[CandidatePlan]:
        """Generate up to ``max_candidates`` geometrically valid candidate plans."""
        if parse_result.status != ParseStatus.SUCCESS or parse_result.intent is None:
            return []
        if not scene_observation.objects:
            return []

        from planning.planning_service import _extract_robot_state

        rob_state = _extract_robot_state(robot_state)
        ee_pos = rob_state.end_effector_position
        intent = parse_result.intent

        subj_sel = select_objects(
            selector=intent.subject,
            scene_observation=scene_observation,
            end_effector_position=ee_pos,
            exclude_container=True,
        )
        if subj_sel.status != PlanningStatus.SUCCESS or not subj_sel.selected_objects:
            return []
        subjects = subj_sel.selected_objects
        selected_ids = [s.object_id for s in subjects]

        placement_planner = PlacementPlanner(self.planning_config)
        dest_obj: ObjectDetection | None = None
        if intent.action == ActionType.MOVE_OBJECT:
            if intent.destination is None:
                return []
            if intent.destination.destination_type in (DestinationType.OBJECT, DestinationType.CONTAINER):
                if intent.destination.target_selector is None:
                    return []
                dest_sel = select_objects(
                    selector=intent.destination.target_selector,
                    scene_observation=scene_observation,
                    end_effector_position=ee_pos,
                    exclude_container=False,
                )
                if dest_sel.status != PlanningStatus.SUCCESS or len(dest_sel.selected_objects) != 1:
                    return []
                dest_obj = dest_sel.selected_objects[0]
                if any(s.object_id == dest_obj.object_id for s in subjects):
                    return []

        candidates: list[CandidatePlan] = []
        seen_signatures: set[tuple[Any, ...]] = set()

        def try_add(cand: CandidatePlan | None) -> None:
            if cand is None or len(candidates) >= self.config.max_candidates:
                return
            sig = tuple(
                (
                    t.subject_object_id,
                    tuple(round(v, 4) for v in t.placement_pose.as_tuple()) if t.placement_pose else None,
                )
                for t in cand.action_plan.tasks
            )
            if sig in seen_signatures:
                return
            seen_signatures.add(sig)
            candidates.append(cand)

        half_cube = 0.5 * self.planning_config.environment.cube_size_m
        orient = OrientationHint(self.planning_config.robot.orientation_hint)

        # Case 1: PICK_UP
        if intent.action == ActionType.PICK_UP or intent.destination is None:
            pls, st, _ = placement_planner.plan_placements(
                subjects=subjects,
                destination=None,
                destination_object=None,
                scene_observation=scene_observation,
                camera_params=rob_state.camera_params,
                robot_rotation_world=rob_state.base_rotation_world,
            )
            if st == PlanningStatus.SUCCESS:
                try_add(
                    _assemble_candidate_plan(
                        candidate_id="cand_01_pick",
                        label=f"Pick up {subjects[0].object_id}",
                        strategy="PICK_UP_NOMINAL",
                        instruction=intent.original_instruction,
                        action_type=intent.action,
                        placements=pls,
                        selected_ids=selected_ids,
                        scene_observation=scene_observation,
                        ee_start=ee_pos,
                        planning_cfg=self.planning_config,
                        complexity_score=float(len(subjects)),
                    )
                )
            return candidates

        dest = intent.destination
        static_others = [
            placement_planner.object_box(o)
            for o in scene_observation.objects
            if o.object_id not in set(selected_ids)
        ]

        # Case 2: Single-subject NEXT_TO -> evaluate all 4 cardinal directions around target.
        if (
            len(subjects) == 1
            and dest.destination_type == DestinationType.OBJECT
            and dest.spatial_relation == SpatialRelation.NEXT_TO
            and dest_obj is not None
        ):
            subj = subjects[0]
            px, py, pz = subj.position_world
            pick_pose = Pose3D(px, py, max(self.planning_config.environment.table_top_z + half_cube, pz), orient)
            rel_map = {
                "RIGHT": SpatialRelation.RIGHT_OF,
                "LEFT": SpatialRelation.LEFT_OF,
                "FRONT": SpatialRelation.FRONT_OF,
                "BEHIND": SpatialRelation.BEHIND,
            }
            for idx, dir_name in enumerate(self.config.next_to_directions, start=1):
                rel = rel_map[dir_name]
                sp_res = compute_object_relation_target(
                    subject=subj,
                    reference=dest_obj,
                    relation=rel,
                    reference_frame=dest.reference_frame,
                    config=self.planning_config,
                    occupied_boxes=static_others,
                    camera_params=rob_state.camera_params,
                    robot_rotation_world=rob_state.base_rotation_world,
                )
                if sp_res.status == PlanningStatus.SUCCESS and sp_res.position_world is not None:
                    pl = PlannedPlacement(
                        subject_object_id=subj.object_id,
                        destination_object_id=dest_obj.object_id,
                        spatial_relation=rel,
                        pick_pose=pick_pose,
                        placement_pose=Pose3D(*sp_res.position_world, orientation_hint=orient),
                        status=PlanningStatus.SUCCESS,
                    )
                    try_add(
                        _assemble_candidate_plan(
                            candidate_id=f"cand_{idx:02d}_{dir_name.lower()}",
                            label=f"Place {dir_name.lower()} of {dest_obj.object_id}",
                            strategy=f"NEXT_TO_{dir_name}",
                            instruction=intent.original_instruction,
                            action_type=intent.action,
                            placements=[pl],
                            selected_ids=selected_ids,
                            scene_observation=scene_observation,
                            ee_start=ee_pos,
                            planning_cfg=self.planning_config,
                            complexity_score=1.0,
                            metadata={"direction": dir_name, "relation": rel.value},
                        )
                    )

        # Case 3: Specific directional object placement (LEFT_OF, RIGHT_OF, FRONT_OF, BEHIND) or RELATIVE_POSITION
        if (
            len(subjects) == 1
            and not candidates
            and dest.destination_type in (DestinationType.OBJECT, DestinationType.RELATIVE_POSITION)
        ):
            subj = subjects[0]
            px, py, pz = subj.position_world
            pick_pose = Pose3D(px, py, max(self.planning_config.environment.table_top_z + half_cube, pz), orient)
            # Evaluate nominal spacing + optional extra clearance variants
            base_cfg = self.planning_config
            for idx, extra_clr in enumerate(self.config.clearance_offset_variants_m, start=1):
                if dest.spatial_relation == SpatialRelation.ON and extra_clr > 0.0:
                    continue
                if extra_clr == 0.0:
                    var_cfg = base_cfg
                else:
                    from dataclasses import replace

                    new_spa = replace(
                        base_cfg.spatial,
                        next_to_clearance_m=base_cfg.spatial.next_to_clearance_m + extra_clr,
                        relative_step_distance_m=base_cfg.spatial.relative_step_distance_m + extra_clr,
                    )
                    var_cfg = replace(base_cfg, spatial=new_spa)

                if dest.destination_type == DestinationType.OBJECT and dest_obj is not None and dest.spatial_relation is not None:
                    sp_res = compute_object_relation_target(
                        subject=subj,
                        reference=dest_obj,
                        relation=dest.spatial_relation,
                        reference_frame=dest.reference_frame,
                        config=var_cfg,
                        occupied_boxes=static_others,
                        camera_params=rob_state.camera_params,
                        robot_rotation_world=rob_state.base_rotation_world,
                    )
                    ref_id = dest_obj.object_id
                elif dest.relative_direction is not None:
                    sp_res = compute_relative_position_target(
                        subject=subj,
                        direction=dest.relative_direction,
                        reference_frame=dest.reference_frame,
                        config=var_cfg,
                        occupied_boxes=static_others,
                        camera_params=rob_state.camera_params,
                        robot_rotation_world=rob_state.base_rotation_world,
                    )
                    ref_id = None
                else:
                    continue

                if sp_res.status == PlanningStatus.SUCCESS and sp_res.position_world is not None:
                    pl = PlannedPlacement(
                        subject_object_id=subj.object_id,
                        destination_object_id=ref_id,
                        spatial_relation=dest.spatial_relation,
                        pick_pose=pick_pose,
                        placement_pose=Pose3D(*sp_res.position_world, orientation_hint=orient),
                        status=PlanningStatus.SUCCESS,
                    )
                    tag = "nominal" if extra_clr == 0.0 else f"clearance_{int(round(extra_clr*1000))}mm"
                    try_add(
                        _assemble_candidate_plan(
                            candidate_id=f"cand_{idx:02d}_{tag}",
                            label=f"Direct placement ({tag})",
                            strategy=f"CLEARANCE_VARIANT_{tag.upper()}",
                            instruction=intent.original_instruction,
                            action_type=intent.action,
                            placements=[pl],
                            selected_ids=selected_ids,
                            scene_observation=scene_observation,
                            ee_start=ee_pos,
                            planning_cfg=self.planning_config,
                            complexity_score=1.0,
                            metadata={"extra_clearance_m": extra_clr},
                        )
                    )

        # Case 4: Single-subject INSIDE container -> expose individual valid container corner slots as candidates
        if (
            len(subjects) == 1
            and dest.destination_type == DestinationType.CONTAINER
            and dest_obj is not None
        ):
            subj = subjects[0]
            px, py, pz = subj.position_world
            pick_pose = Pose3D(px, py, max(self.planning_config.environment.table_top_z + half_cube, pz), orient)
            existing_inner = [
                placement_planner.object_box(o)
                for o in scene_observation.objects
                if o.object_id != subj.object_id and o.category.lower() != "container"
            ]
            allocator = ContainerSlotAllocator(dest_obj.position_world[:2], self.planning_config, existing_inner)
            slots: list[tuple[float, float, float]] = []
            for _ in range(self.config.max_container_slot_candidates):
                sl = allocator.allocate_next_slot()
                if sl is None:
                    break
                slots.append(sl)
            for idx, sl in enumerate(slots, start=1):
                pl = PlannedPlacement(
                    subject_object_id=subj.object_id,
                    destination_object_id=dest_obj.object_id,
                    spatial_relation=SpatialRelation.INSIDE,
                    pick_pose=pick_pose,
                    placement_pose=Pose3D(*sl, orientation_hint=orient),
                    status=PlanningStatus.SUCCESS,
                )
                try_add(
                    _assemble_candidate_plan(
                        candidate_id=f"cand_{idx:02d}_slot_{idx}",
                        label=f"Container slot {idx} ({sl[0]:.3f}, {sl[1]:.3f})",
                        strategy=f"CONTAINER_SLOT_{idx}",
                        instruction=intent.original_instruction,
                        action_type=intent.action,
                        placements=[pl],
                        selected_ids=selected_ids,
                        scene_observation=scene_observation,
                        ee_start=ee_pos,
                        planning_cfg=self.planning_config,
                        complexity_score=1.2,
                        metadata={"slot_index": idx, "slot_xyz": list(sl)},
                    )
                )

        # Case 5: Multi-object (e.g., Put all cubes inside container) -> different deterministic task orderings
        if len(subjects) > 1:
            orderings: list[tuple[str, list[ObjectDetection]]] = [
                ("nearest_first", list(subjects)),
                ("farthest_first", list(reversed(subjects))),
                ("left_to_right_y", sorted(subjects, key=lambda o: (o.position_world[1], o.object_id))),
                ("front_to_back_x", sorted(subjects, key=lambda o: (-o.position_world[0], o.object_id))),
            ][: self.config.max_multi_object_orderings]
            for idx, (ord_name, ord_subjs) in enumerate(orderings, start=1):
                pls, st, _ = placement_planner.plan_placements(
                    subjects=ord_subjs,
                    destination=dest,
                    destination_object=dest_obj,
                    scene_observation=scene_observation,
                    camera_params=rob_state.camera_params,
                    robot_rotation_world=rob_state.base_rotation_world,
                )
                if st == PlanningStatus.SUCCESS:
                    try_add(
                        _assemble_candidate_plan(
                            candidate_id=f"cand_{idx:02d}_{ord_name}",
                            label=f"Multi-object ordering: {ord_name}",
                            strategy=f"ORDERING_{ord_name.upper()}",
                            instruction=intent.original_instruction,
                            action_type=intent.action,
                            placements=pls,
                            selected_ids=[s.object_id for s in ord_subjs],
                            scene_observation=scene_observation,
                            ee_start=ee_pos,
                            planning_cfg=self.planning_config,
                            complexity_score=float(len(ord_subjs)),
                            metadata={"ordering": ord_name, "sequence": [s.object_id for s in ord_subjs]},
                        )
                    )

        # Ultimate fallback: default Stage 4 plan if none matched specific branching above
        if not candidates:
            pls, st, _ = placement_planner.plan_placements(
                subjects=subjects,
                destination=dest,
                destination_object=dest_obj,
                scene_observation=scene_observation,
                camera_params=rob_state.camera_params,
                robot_rotation_world=rob_state.base_rotation_world,
            )
            if st == PlanningStatus.SUCCESS:
                try_add(
                    _assemble_candidate_plan(
                        candidate_id="cand_01_nominal",
                        label="Nominal Stage 4 plan",
                        strategy="STAGE4_NOMINAL",
                        instruction=intent.original_instruction,
                        action_type=intent.action,
                        placements=pls,
                        selected_ids=selected_ids,
                        scene_observation=scene_observation,
                        ee_start=ee_pos,
                        planning_cfg=self.planning_config,
                        complexity_score=float(len(subjects)),
                    )
                )

        return candidates
