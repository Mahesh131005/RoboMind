"""Stage 4 Task Planning, Spatial Reasoning, and Feasibility tests."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from language import CommandService, ObjectCategory, ObjectColor, ObjectSelector, ParseResult, ParseStatus, Quantifier, ReferenceFrame, RelativeDirection, SelectionStrategy, SpatialRelation
from perception import MuJoCoCamera, SceneObservation, SceneUnderstanding
from perception.scene_understanding import ObjectDetection
from planning import (
    IK_NOT_VERIFIED_LABEL,
    PLAN_SCHEMA_VERSION,
    ActionPlan,
    BoundingBox2D,
    ContainerSlotAllocator,
    FeasibilityChecker,
    FeasibilitySeverity,
    OrientationHint,
    PlacementPlanner,
    PlanningConfig,
    PlanningService,
    PlanningStatus,
    Pose3D,
    PrimitiveAction,
    RobotPlanningState,
    TaskPlanner,
    compute_object_relation_target,
    compute_relative_position_target,
    create_plan,
    direction_to_world_vector,
    euclidean_distance_3d,
    frame_axes_from_camera,
    frame_axes_from_robot_base,
    is_within_tabletop_workspace,
    normalize_vector,
    planar_distance_2d,
    select_objects,
    world_frame_axes,
)
from simulation import SimulationRunner, load_stage1_config


PROJECT_ROOT = Path(__file__).resolve().parent.parent
PLANNING_CFG_PATH = PROJECT_ROOT / "configs" / "planning_config.json"
LANGUAGE_CFG_PATH = PROJECT_ROOT / "configs" / "language_config.json"
PERCEPTION_CFG_PATH = PROJECT_ROOT / "configs" / "perception_config.json"


@pytest.fixture
def planning_cfg() -> PlanningConfig:
    return PlanningConfig.from_json(PLANNING_CFG_PATH)


@pytest.fixture
def cmd_service() -> CommandService:
    return CommandService(config_path=LANGUAGE_CFG_PATH)


@pytest.fixture
def planning_service(planning_cfg: PlanningConfig) -> PlanningService:
    return PlanningService(config=planning_cfg)


@pytest.fixture
def sample_scene() -> SceneObservation:
    """Deterministic tabletop SceneObservation with 4 cubes and 1 container."""
    return SceneObservation(
        timestamp=0.2,
        image_width=640,
        image_height=480,
        processing_time_ms=30.0,
        objects=[
            ObjectDetection("cube_red", "cube", "RED", (276, 332, 22, 25), (286.7, 343.6), (0.44, -0.20, 0.025), 412, 0.74),
            ObjectDetection("cube_blue", "cube", "BLUE", (314, 341, 22, 25), (324.6, 352.8), (0.56, -0.14, 0.025), 423, 0.76),
            ObjectDetection("cube_green", "cube", "GREEN", (331, 306, 20, 23), (340.5, 317.4), (0.44, 0.04, 0.025), 358, 0.71),
            ObjectDetection("cube_yellow", "cube", "YELLOW", (355, 325, 21, 25), (364.9, 336.7), (0.58, 0.02, 0.025), 401, 0.76),
            ObjectDetection("container", "container", "PURPLE", (353, 268, 87, 61), (395.8, 296.9), (0.48, 0.28, 0.0375), 3423, 0.70),
        ],
    )


@pytest.fixture
def sample_robot_state() -> RobotPlanningState:
    return RobotPlanningState(end_effector_position=(0.5545, 0.0, 0.6242))


@pytest.fixture(scope="module")
def live_pipeline_context() -> tuple[SceneObservation, RobotPlanningState]:
    """Capture real Stage 2 SceneObservation + MuJoCo end-effector pose."""
    runner = SimulationRunner(config=load_stage1_config(root_dir=PROJECT_ROOT))
    runner.run_headless(num_steps=100)
    with MuJoCoCamera(runner.model, runner.data, camera_name="overview", width=640, height=480) as cam:
        cam_obs = cam.capture_observation()
    scene_obs = SceneUnderstanding(config_path=PERCEPTION_CFG_PATH).detect_scene(
        cam_obs.rgb, cam_obs.depth, cam_obs.camera_params, cam_obs.timestamp
    )
    ee = runner.env.get_end_effector_position()
    robot_state = RobotPlanningState(
        end_effector_position=(float(ee[0]), float(ee[1]), float(ee[2])),
        camera_params=cam_obs.camera_params,
    )
    return scene_obs, robot_state


# --- A. Geometry Tests ---


def test_euclidean_and_planar_distances() -> None:
    assert euclidean_distance_3d((0.0, 0.0, 0.0), (0.3, 0.4, 0.0)) == pytest.approx(0.5)
    assert planar_distance_2d((0.0, 0.0, 5.0), (0.3, 0.4, -2.0)) == pytest.approx(0.5)


def test_vector_normalization_and_zero_rejection() -> None:
    unit = normalize_vector((3.0, 4.0, 0.0))
    assert np.allclose(unit, np.array([0.6, 0.8, 0.0]))
    with pytest.raises(ValueError):
        normalize_vector((0.0, 0.0, 0.0))


def test_invalid_non_finite_pose_rejected() -> None:
    with pytest.raises(ValueError):
        Pose3D(float("nan"), 0.0, 0.025)
    with pytest.raises(ValueError):
        Pose3D(0.5, float("inf"), 0.025)


def test_camera_frame_horizontal_axes_and_directions(live_pipeline_context) -> None:
    _, robot_state = live_pipeline_context
    axes = frame_axes_from_camera(robot_state.camera_params)
    assert axes.right_xy[2] == pytest.approx(0.0)
    assert axes.forward_xy[2] == pytest.approx(0.0)
    assert float(np.dot(axes.right_xy, axes.forward_xy)) == pytest.approx(0.0, abs=1e-6)
    # Default overview camera looks from +X,-Y toward origin: right points (+x,+y), left points (-x,-y).
    left_vec = direction_to_world_vector(
        RelativeDirection.LEFT, ReferenceFrame.OVERVIEW_CAMERA, camera_params=robot_state.camera_params
    )
    assert left_vec[0] < 0.0 and left_vec[1] < 0.0


def test_robot_base_and_world_frame_conversions() -> None:
    w_axes = world_frame_axes()
    assert np.allclose(w_axes.forward_xy, np.array([1.0, 0.0, 0.0]))
    assert np.allclose(w_axes.right_xy, np.array([0.0, -1.0, 0.0]))

    # Rotate robot base 90 deg CCW around Z -> robot +X points along world +Y.
    rot_90 = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    r_axes = frame_axes_from_robot_base(rot_90)
    assert np.allclose(r_axes.forward_xy, np.array([0.0, 1.0, 0.0]), atol=1e-6)
    assert np.allclose(r_axes.right_xy, np.array([1.0, 0.0, 0.0]), atol=1e-6)


# --- B. Object Selection Tests ---


def test_select_exact_object(sample_scene: SceneObservation, sample_robot_state: RobotPlanningState) -> None:
    sel = ObjectSelector(ObjectCategory.CUBE, ObjectColor.RED, Quantifier.ONE, SelectionStrategy.EXACT, resolved_object_ids=["cube_red"])
    res = select_objects(sel, sample_scene, sample_robot_state.end_effector_position)
    assert res.status == PlanningStatus.SUCCESS
    assert [o.object_id for o in res.selected_objects] == ["cube_red"]


def test_select_nearest_and_farthest_from_end_effector(
    sample_scene: SceneObservation,
    sample_robot_state: RobotPlanningState,
) -> None:
    # Near (0.5545, 0.0, 0.6242): cube_yellow (0.58, 0.02) is closest; cube_red (0.44, -0.20) is farthest.
    near_sel = ObjectSelector(ObjectCategory.OBJECT, None, Quantifier.ONE, SelectionStrategy.NEAREST)
    near_res = select_objects(near_sel, sample_scene, sample_robot_state.end_effector_position)
    assert near_res.status == PlanningStatus.SUCCESS
    assert near_res.selected_objects[0].object_id == "cube_yellow"

    far_sel = ObjectSelector(ObjectCategory.OBJECT, None, Quantifier.ONE, SelectionStrategy.FARTHEST)
    far_res = select_objects(far_sel, sample_scene, sample_robot_state.end_effector_position)
    assert far_res.status == PlanningStatus.SUCCESS
    assert far_res.selected_objects[0].object_id == "cube_red"


def test_select_all_objects_sorted_and_excludes_container(
    sample_scene: SceneObservation,
    sample_robot_state: RobotPlanningState,
) -> None:
    all_sel = ObjectSelector(ObjectCategory.OBJECT, None, Quantifier.ALL, SelectionStrategy.EXACT)
    res = select_objects(all_sel, sample_scene, sample_robot_state.end_effector_position, exclude_container=True)
    assert res.status == PlanningStatus.SUCCESS
    assert len(res.selected_objects) == 4
    assert "container" not in [o.object_id for o in res.selected_objects]
    assert res.selected_objects[0].object_id == "cube_yellow"
    assert res.selected_objects[-1].object_id == "cube_red"


def test_select_missing_and_ambiguous_objects(
    sample_scene: SceneObservation,
    sample_robot_state: RobotPlanningState,
) -> None:
    missing_sel = ObjectSelector(ObjectCategory.CUBE, ObjectColor.PURPLE, Quantifier.ONE, SelectionStrategy.EXACT)
    res_miss = select_objects(missing_sel, sample_scene, sample_robot_state.end_effector_position)
    assert res_miss.status == PlanningStatus.INVALID

    ambig_sel = ObjectSelector(ObjectCategory.CUBE, None, Quantifier.ONE, SelectionStrategy.EXACT)
    res_ambig = select_objects(ambig_sel, sample_scene, sample_robot_state.end_effector_position)
    assert res_ambig.status == PlanningStatus.AMBIGUOUS


# --- C. Spatial Reasoning Tests ---


@pytest.mark.parametrize(
    "relation",
    [
        SpatialRelation.NEXT_TO,
        SpatialRelation.LEFT_OF,
        SpatialRelation.RIGHT_OF,
        SpatialRelation.FRONT_OF,
        SpatialRelation.BEHIND,
        SpatialRelation.ON,
    ],
)
def test_spatial_relations_generate_valid_targets(
    sample_scene: SceneObservation,
    planning_cfg: PlanningConfig,
    relation: SpatialRelation,
) -> None:
    subj = sample_scene.objects[1]  # cube_blue
    ref = sample_scene.objects[0]   # cube_red (clear surroundings on all 4 sides)
    half = 0.5 * planning_cfg.environment.cube_size_m
    occupied = [
        BoundingBox2D.from_center(o.position_world[0], o.position_world[1], half, half)
        for o in sample_scene.objects
        if o.object_id not in {subj.object_id, "container"}
    ]
    res = compute_object_relation_target(
        subject=subj,
        reference=ref,
        relation=relation,
        reference_frame=ReferenceFrame.WORLD,
        config=planning_cfg,
        occupied_boxes=occupied,
    )
    assert res.status == PlanningStatus.SUCCESS
    assert res.position_world is not None
    if relation == SpatialRelation.ON:
        assert res.position_world[2] == pytest.approx(0.075)
    else:
        assert res.position_world[2] == pytest.approx(0.025)


def test_relative_position_displacement(
    sample_scene: SceneObservation,
    planning_cfg: PlanningConfig,
) -> None:
    subj = sample_scene.objects[3]  # cube_yellow at (0.58, 0.02, 0.025)
    res = compute_relative_position_target(
        subject=subj,
        direction=RelativeDirection.LEFT,
        reference_frame=ReferenceFrame.WORLD,
        config=planning_cfg,
        occupied_boxes=[],
    )
    assert res.status == PlanningStatus.SUCCESS
    assert res.position_world[0] == pytest.approx(0.58)
    assert res.position_world[1] == pytest.approx(0.02 + planning_cfg.spatial.relative_step_distance_m)


# --- D. Placement & Container Allocation Tests ---


def test_tabletop_workspace_boundary_check(planning_cfg: PlanningConfig) -> None:
    half = 0.5 * planning_cfg.environment.cube_size_m
    assert is_within_tabletop_workspace(0.50, 0.00, half, planning_cfg.environment) is True
    assert is_within_tabletop_workspace(1.50, 0.00, half, planning_cfg.environment) is False
    assert is_within_tabletop_workspace(0.05, 0.00, half, planning_cfg.environment) is False


def test_container_slot_allocator_capacity_and_non_overlap(planning_cfg: PlanningConfig) -> None:
    allocator = ContainerSlotAllocator((0.48, 0.28), planning_cfg)
    assert allocator.capacity == 4

    slots = [allocator.allocate_next_slot() for _ in range(4)]
    assert all(s is not None for s in slots)
    assert allocator.allocate_next_slot() is None  # 5th cube overflows capacity

    half = 0.5 * planning_cfg.environment.cube_size_m
    interior = BoundingBox2D.from_center(0.48, 0.28, 0.10, 0.10)
    boxes = [BoundingBox2D.from_center(s[0], s[1], half, half) for s in slots if s is not None]
    for i, b in enumerate(boxes):
        assert interior.contains_box(b, margin=planning_cfg.environment.container.wall_clearance_m - 1e-6)
        assert slots[i][2] == pytest.approx(0.035)
        for j in range(i + 1, len(boxes)):
            assert not b.overlaps(boxes[j], clearance=planning_cfg.spatial.collision_clearance_m)


def test_container_overflow_returns_infeasible(
    planning_cfg: PlanningConfig,
    sample_robot_state: RobotPlanningState,
    cmd_service: CommandService,
) -> None:
    five_cube_scene = SceneObservation(
        timestamp=0.2,
        image_width=640,
        image_height=480,
        processing_time_ms=20.0,
        objects=[
            ObjectDetection("cube_red", "cube", "RED", (10, 10, 20, 20), (20.0, 20.0), (0.40, -0.20, 0.025), 400, 0.8),
            ObjectDetection("cube_blue", "cube", "BLUE", (30, 10, 20, 20), (40.0, 20.0), (0.50, -0.20, 0.025), 400, 0.8),
            ObjectDetection("cube_green", "cube", "GREEN", (50, 10, 20, 20), (60.0, 20.0), (0.40, -0.05, 0.025), 400, 0.8),
            ObjectDetection("cube_yellow", "cube", "YELLOW", (70, 10, 20, 20), (80.0, 20.0), (0.50, -0.05, 0.025), 400, 0.8),
            ObjectDetection("cube_red_2", "cube", "RED", (90, 10, 20, 20), (100.0, 20.0), (0.60, -0.05, 0.025), 400, 0.8),
            ObjectDetection("container", "container", "PURPLE", (200, 200, 80, 60), (240.0, 230.0), (0.48, 0.28, 0.0375), 3000, 0.8),
        ],
    )
    parse_res = cmd_service.process_instruction("Put all cubes inside the container.", five_cube_scene)
    plan = create_plan(parse_res, five_cube_scene, sample_robot_state, planning_cfg)
    assert plan.status == PlanningStatus.INFEASIBLE


def test_placement_avoids_overlapping_existing_cube(
    planning_cfg: PlanningConfig,
    sample_scene: SceneObservation,
) -> None:
    # Block the RIGHT side of cube_green; NEXT_TO must choose another free direction.
    green = sample_scene.objects[2]
    blue = sample_scene.objects[1]
    from language.schemas import DestinationSpec, DestinationType

    dest = DestinationSpec(
        destination_type=DestinationType.OBJECT,
        target_selector=ObjectSelector(ObjectCategory.CUBE, ObjectColor.GREEN),
        spatial_relation=SpatialRelation.NEXT_TO,
        reference_frame=ReferenceFrame.WORLD,
    )
    planner = PlacementPlanner(planning_cfg)
    # Create a scene where a dummy cube occupies RIGHT (-Y) of green (0.44, 0.04 - 0.09 = -0.05).
    blocked_scene = SceneObservation(
        timestamp=0.2,
        image_width=640,
        image_height=480,
        processing_time_ms=20.0,
        objects=list(sample_scene.objects)
        + [
            ObjectDetection("cube_blocker", "cube", "RED", (0, 0, 10, 10), (5.0, 5.0), (0.44, -0.05, 0.025), 300, 0.8)
        ],
    )
    placements, status, _ = planner.plan_placements([blue], dest, green, blocked_scene)
    assert status == PlanningStatus.SUCCESS
    px, py, _ = placements[0].placement_pose.as_tuple()
    assert math.hypot(px - 0.44, py - (-0.05)) > 0.055


# --- E. Task Planning Tests ---


def test_pick_up_sequence_has_four_ordered_primitives(
    planning_cfg: PlanningConfig,
    sample_scene: SceneObservation,
    sample_robot_state: RobotPlanningState,
    cmd_service: CommandService,
) -> None:
    parse_res = cmd_service.process_instruction("Pick up the red cube.", sample_scene)
    plan = create_plan(parse_res, sample_scene, sample_robot_state, planning_cfg)
    assert plan.status == PlanningStatus.SUCCESS
    assert [a.primitive for a in plan.ordered_actions] == [
        PrimitiveAction.APPROACH_OBJECT,
        PrimitiveAction.DESCEND_TO_GRASP,
        PrimitiveAction.CLOSE_GRIPPER,
        PrimitiveAction.LIFT_OBJECT,
    ]
    assert plan.total_step_count == 4
    assert plan.ordered_actions[0].target_pose.orientation_hint == OrientationHint.TOP_DOWN


def test_move_object_sequence_has_nine_ordered_primitives(
    planning_cfg: PlanningConfig,
    sample_scene: SceneObservation,
    sample_robot_state: RobotPlanningState,
    cmd_service: CommandService,
) -> None:
    parse_res = cmd_service.process_instruction("Move the blue cube next to the green cube.", sample_scene)
    plan = create_plan(parse_res, sample_scene, sample_robot_state, planning_cfg)
    assert plan.status == PlanningStatus.SUCCESS
    assert [a.primitive for a in plan.ordered_actions] == [
        PrimitiveAction.APPROACH_OBJECT,
        PrimitiveAction.DESCEND_TO_GRASP,
        PrimitiveAction.CLOSE_GRIPPER,
        PrimitiveAction.LIFT_OBJECT,
        PrimitiveAction.MOVE_TO_TARGET,
        PrimitiveAction.DESCEND_TO_PLACE,
        PrimitiveAction.OPEN_GRIPPER,
        PrimitiveAction.RETREAT,
        PrimitiveAction.VERIFY_PLACEMENT,
    ]
    for action in plan.ordered_actions:
        assert action.preconditions
        assert action.expected_outcome
        assert action.safety_constraints


def test_multi_object_all_cubes_generates_unique_step_ids_and_slots(
    planning_cfg: PlanningConfig,
    sample_scene: SceneObservation,
    sample_robot_state: RobotPlanningState,
    cmd_service: CommandService,
) -> None:
    parse_res = cmd_service.process_instruction("Put all cubes inside the container.", sample_scene)
    plan = create_plan(parse_res, sample_scene, sample_robot_state, planning_cfg)
    assert plan.status == PlanningStatus.SUCCESS
    assert len(plan.tasks) == 4
    assert plan.total_step_count == 36
    step_ids = [a.step_id for a in plan.ordered_actions]
    assert len(step_ids) == len(set(step_ids))
    placement_positions = [t.placement_pose.as_tuple() for t in plan.tasks]
    assert len(set(placement_positions)) == 4


# --- F. Safety & Feasibility Tests ---


def test_ik_reachability_explicitly_marked_not_yet_verified(
    planning_cfg: PlanningConfig,
    sample_scene: SceneObservation,
    sample_robot_state: RobotPlanningState,
    cmd_service: CommandService,
) -> None:
    parse_res = cmd_service.process_instruction("Pick up the red cube.", sample_scene)
    plan = create_plan(parse_res, sample_scene, sample_robot_state, planning_cfg)
    assert plan.ik_reachability == IK_NOT_VERIFIED_LABEL
    ik_checks = [c for c in plan.feasibility_checks if c.check_name == "ik_reachability"]
    assert len(ik_checks) == 1
    assert IK_NOT_VERIFIED_LABEL in ik_checks[0].message


def test_self_placement_and_invalid_parse_result_rejected(
    planning_cfg: PlanningConfig,
    sample_scene: SceneObservation,
    sample_robot_state: RobotPlanningState,
    cmd_service: CommandService,
) -> None:
    bad_parse = cmd_service.process_instruction("Move the blue cube next to the blue cube.", sample_scene)
    plan = create_plan(bad_parse, sample_scene, sample_robot_state, planning_cfg)
    assert plan.status == PlanningStatus.INVALID
    assert plan.total_step_count == 0


def test_out_of_bounds_object_marked_infeasible(
    planning_cfg: PlanningConfig,
    sample_robot_state: RobotPlanningState,
    cmd_service: CommandService,
) -> None:
    far_scene = SceneObservation(
        timestamp=0.2,
        image_width=640,
        image_height=480,
        processing_time_ms=20.0,
        objects=[
            ObjectDetection("cube_red", "cube", "RED", (10, 10, 20, 20), (20.0, 20.0), (2.50, 0.0, 0.025), 400, 0.8),
        ],
    )
    parse_res = cmd_service.process_instruction("Pick up the red cube.", far_scene)
    plan = create_plan(parse_res, far_scene, sample_robot_state, planning_cfg)
    assert plan.status == PlanningStatus.INFEASIBLE


def test_feasibility_checker_flags_bad_stacking_support(
    planning_cfg: PlanningConfig,
    sample_scene: SceneObservation,
) -> None:
    from planning.schemas import ManipulationTask

    checker = FeasibilityChecker(planning_cfg)
    # Place red cube shifted 3 cm off-center on blue cube -> insufficient overlap (< 85%).
    bad_task = ManipulationTask(
        task_id="task_01",
        subject_object_id="cube_red",
        destination_object_id="cube_blue",
        spatial_relation=SpatialRelation.ON,
        pick_pose=Pose3D(0.44, -0.20, 0.025),
        placement_pose=Pose3D(0.59, -0.14, 0.075),
        ordered_actions=[],
        status=PlanningStatus.SUCCESS,
    )
    checks = checker.evaluate_tasks([bad_task], sample_scene)
    stack_check = next(c for c in checks if c.check_name == "stacking_support_area")
    assert stack_check.passed is False
    assert stack_check.severity == FeasibilitySeverity.ERROR


def test_non_finite_robot_state_returns_invalid(
    planning_cfg: PlanningConfig,
    sample_scene: SceneObservation,
    cmd_service: CommandService,
) -> None:
    parse_res = cmd_service.process_instruction("Pick up the red cube.", sample_scene)
    plan = create_plan(parse_res, sample_scene, (float("nan"), 0.0, 0.5), planning_cfg)
    assert plan.status == PlanningStatus.INVALID


# --- G. End-to-End Integration & Serialization Tests ---


@pytest.mark.parametrize(
    ("instruction", "expected_tasks", "expected_steps"),
    [
        ("Move the blue cube next to the green cube", 1, 9),
        ("Put all cubes inside the container", 4, 36),
        ("Move the nearest object to the left", 1, 9),
        ("Place the red cube on top of the blue cube", 1, 9),
        ("Pick up the yellow cube and place it inside the container", 1, 9),
    ],
)
def test_end_to_end_live_stage2_and_stage3_planning(
    live_pipeline_context,
    cmd_service: CommandService,
    planning_service: PlanningService,
    instruction: str,
    expected_tasks: int,
    expected_steps: int,
) -> None:
    scene_obs, robot_state = live_pipeline_context
    parse_res = cmd_service.process_instruction(instruction, scene_observation=scene_obs)
    assert parse_res.status == ParseStatus.SUCCESS

    plan = planning_service.create_plan(parse_res, scene_obs, robot_state)
    assert plan.status == PlanningStatus.SUCCESS
    assert len(plan.tasks) == expected_tasks
    assert plan.total_step_count == expected_steps
    assert plan.ik_reachability == IK_NOT_VERIFIED_LABEL
    assert plan.schema_version == PLAN_SCHEMA_VERSION


def test_action_plan_json_round_trip(
    live_pipeline_context,
    cmd_service: CommandService,
    planning_service: PlanningService,
) -> None:
    scene_obs, robot_state = live_pipeline_context
    parse_res = cmd_service.process_instruction("Put all cubes inside the container", scene_obs)
    plan = planning_service.create_plan(parse_res, scene_obs, robot_state)

    payload = plan.to_json()
    parsed_dict = json.loads(payload)
    assert parsed_dict["status"] == "SUCCESS"
    assert parsed_dict["ik_reachability"] == IK_NOT_VERIFIED_LABEL

    restored = ActionPlan.from_json(payload)
    assert restored == plan


def test_planning_service_handles_ambiguous_and_empty_scene(
    planning_service: PlanningService,
    sample_scene: SceneObservation,
    sample_robot_state: RobotPlanningState,
    cmd_service: CommandService,
) -> None:
    ambig_parse = cmd_service.process_instruction("Pick up the cube.", sample_scene)
    plan_ambig = planning_service.create_plan(ambig_parse, sample_scene, sample_robot_state)
    assert plan_ambig.status == PlanningStatus.AMBIGUOUS
    assert plan_ambig.total_step_count == 0

    valid_parse = cmd_service.process_instruction("Pick up the red cube.")
    empty_scene = SceneObservation(0.0, 640, 480, objects=[], processing_time_ms=1.0)
    plan_empty = planning_service.create_plan(valid_parse, empty_scene, sample_robot_state)
    assert plan_empty.status == PlanningStatus.INVALID


def test_resolve_spatial_destination_rejects_invalid_dispatch(
    planning_cfg: PlanningConfig,
    sample_scene: SceneObservation,
) -> None:
    from language.schemas import DestinationSpec, DestinationType
    from planning import resolve_spatial_destination

    dest = DestinationSpec(
        destination_type=DestinationType.CONTAINER,
        target_selector=ObjectSelector(ObjectCategory.CONTAINER),
        spatial_relation=SpatialRelation.INSIDE,
    )
    res = resolve_spatial_destination(
        subject=sample_scene.objects[0],
        destination=dest,
        reference_object=sample_scene.objects[4],
        config=planning_cfg,
        occupied_boxes=[],
    )
    assert res.status == PlanningStatus.INVALID
