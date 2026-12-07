"""Stage 3 Natural Language Understanding and Entity Resolution tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from language import (
    SCHEMA_VERSION,
    ActionType,
    CommandService,
    DestinationType,
    InstructionNormalizer,
    ObjectCategory,
    ObjectColor,
    ParseResult,
    ParseStatus,
    Quantifier,
    ReferenceFrame,
    RelativeDirection,
    SelectionStrategy,
    SpatialRelation,
)
from perception import MuJoCoCamera, SceneObservation, SceneUnderstanding
from perception.scene_understanding import ObjectDetection
from simulation import SimulationRunner, load_stage1_config


PROJECT_ROOT = Path(__file__).resolve().parent.parent
LANGUAGE_CFG = PROJECT_ROOT / "configs" / "language_config.json"
PERCEPTION_CFG = PROJECT_ROOT / "configs" / "perception_config.json"


@pytest.fixture
def service() -> CommandService:
    return CommandService(config_path=LANGUAGE_CFG)


@pytest.fixture
def normalizer() -> InstructionNormalizer:
    return InstructionNormalizer()


@pytest.fixture
def synthetic_scene() -> SceneObservation:
    """Synthetic SceneObservation matching standard tabletop objects."""
    return SceneObservation(
        timestamp=0.2,
        image_width=640,
        image_height=480,
        processing_time_ms=25.0,
        objects=[
            ObjectDetection("cube_red", "cube", "RED", (276, 332, 22, 25), (286.7, 343.6), (0.44, -0.20, 0.025), 412, 0.74),
            ObjectDetection("cube_blue", "cube", "BLUE", (314, 341, 22, 25), (324.6, 352.8), (0.56, -0.14, 0.025), 423, 0.76),
            ObjectDetection("cube_green", "cube", "GREEN", (331, 306, 20, 23), (340.5, 317.4), (0.44, 0.04, 0.025), 358, 0.71),
            ObjectDetection("cube_yellow", "cube", "YELLOW", (355, 325, 21, 25), (364.9, 336.7), (0.58, 0.02, 0.025), 401, 0.76),
            ObjectDetection("container", "container", "PURPLE", (353, 268, 87, 61), (395.8, 296.9), (0.48, 0.28, 0.0375), 3423, 0.70),
        ],
    )


@pytest.fixture(scope="module")
def live_scene_observation() -> SceneObservation:
    """Capture an actual Stage 2 SceneObservation from the MuJoCo simulator."""
    runner = SimulationRunner(config=load_stage1_config(root_dir=PROJECT_ROOT))
    runner.run_headless(num_steps=100)
    with MuJoCoCamera(runner.model, runner.data, camera_name="overview", width=640, height=480) as cam:
        cam_obs = cam.capture_observation()
    scene_model = SceneUnderstanding(config_path=PERCEPTION_CFG)
    return scene_model.detect_scene(cam_obs.rgb, cam_obs.depth, cam_obs.camera_params, cam_obs.timestamp)


# --- A. Normalization Tests ---


def test_normalizer_lowercase_and_uppercase(normalizer: InstructionNormalizer) -> None:
    res = normalizer.normalize("PICK UP THE RED CUBE")
    assert res.original_instruction == "PICK UP THE RED CUBE"
    assert res.normalized_instruction == "pick up red cube"


def test_normalizer_whitespace_and_punctuation(normalizer: InstructionNormalizer) -> None:
    res = normalizer.normalize("   Pick   up   the   blue   cube!?!  ")
    assert res.normalized_instruction == "pick up blue cube"


def test_normalizer_action_and_object_synonyms(normalizer: InstructionNormalizer) -> None:
    assert normalizer.normalize("Grab the red block").normalized_instruction == "pick up red cube"
    assert normalizer.normalize("Grasp the green block").normalized_instruction == "pick up green cube"
    assert normalizer.normalize("Collect the yellow block").normalized_instruction == "pick up yellow cube"
    assert normalizer.normalize("Shift the blue block beside the bin").normalized_instruction == "move blue cube next to container"


def test_normalizer_spatial_synonyms(normalizer: InstructionNormalizer) -> None:
    assert normalizer.normalize("Place the red cube adjacent to the blue cube").normalized_instruction == "place red cube next to blue cube"
    assert normalizer.normalize("Put all blocks into the box").normalized_instruction == "place all cubes in container"
    assert normalizer.normalize("Put the red cube on top of the blue cube").normalized_instruction == "place red cube on blue cube"


def test_normalizer_contextual_put_and_filler_words(normalizer: InstructionNormalizer) -> None:
    res_dir = normalizer.normalize("Could you please put the red block to the left?")
    assert res_dir.normalized_instruction == "move red cube to left"

    res_rel = normalizer.normalize("Kindly put the red block inside the tray now")
    assert res_rel.normalized_instruction == "place red cube in container"


def test_normalizer_extracts_reference_frame_override(normalizer: InstructionNormalizer) -> None:
    res = normalizer.normalize("Move the nearest object to the left in robot base frame")
    assert res.reference_frame_override == ReferenceFrame.ROBOT_BASE
    assert res.normalized_instruction == "move nearest object to left"


# --- B. Command Parsing Tests ---


def test_parse_pick_up_family_a(service: CommandService) -> None:
    res = service.process_instruction("Pick up the red cube.")
    assert res.status == ParseStatus.SUCCESS
    assert res.intent is not None
    assert res.intent.action == ActionType.PICK_UP
    assert res.intent.subject.category == ObjectCategory.CUBE
    assert res.intent.subject.color == ObjectColor.RED
    assert res.intent.subject.quantifier == Quantifier.ONE
    assert res.intent.subject.selection_strategy == SelectionStrategy.EXACT
    assert res.intent.destination is None


def test_parse_move_next_to_family_b(service: CommandService) -> None:
    res = service.process_instruction("Move the blue cube next to the green cube.")
    assert res.status == ParseStatus.SUCCESS
    assert res.intent is not None
    assert res.intent.action == ActionType.MOVE_OBJECT
    assert res.intent.subject.color == ObjectColor.BLUE
    assert res.intent.destination is not None
    assert res.intent.destination.destination_type == DestinationType.OBJECT
    assert res.intent.destination.target_selector is not None
    assert res.intent.destination.target_selector.color == ObjectColor.GREEN
    assert res.intent.relation == SpatialRelation.NEXT_TO


def test_parse_put_all_inside_container_family_c(service: CommandService) -> None:
    res = service.process_instruction("Put all cubes inside the container.")
    assert res.status == ParseStatus.SUCCESS
    assert res.intent is not None
    assert res.intent.action == ActionType.MOVE_OBJECT
    assert res.intent.subject.category == ObjectCategory.CUBE
    assert res.intent.subject.quantifier == Quantifier.ALL
    assert res.intent.destination is not None
    assert res.intent.destination.destination_type == DestinationType.CONTAINER
    assert res.intent.relation == SpatialRelation.INSIDE


def test_parse_nearest_object_relative_direction_family_d(service: CommandService) -> None:
    res = service.process_instruction("Move the nearest object to the left.")
    assert res.status == ParseStatus.SUCCESS
    assert res.intent is not None
    assert res.intent.subject.category == ObjectCategory.OBJECT
    assert res.intent.subject.selection_strategy == SelectionStrategy.NEAREST
    assert res.intent.destination is not None
    assert res.intent.destination.destination_type == DestinationType.RELATIVE_POSITION
    assert res.intent.destination.relative_direction == RelativeDirection.LEFT
    assert res.intent.destination.reference_frame == ReferenceFrame.OVERVIEW_CAMERA


def test_parse_farthest_selection_and_robot_frame(service: CommandService) -> None:
    res = service.process_instruction("Shift the farthest cube to the right in robot frame.")
    assert res.status == ParseStatus.SUCCESS
    assert res.intent is not None
    assert res.intent.subject.selection_strategy == SelectionStrategy.FARTHEST
    assert res.intent.destination is not None
    assert res.intent.destination.relative_direction == RelativeDirection.RIGHT
    assert res.intent.destination.reference_frame == ReferenceFrame.ROBOT_BASE


@pytest.mark.parametrize(
    ("text", "expected_relation"),
    [
        ("Place the red cube to the left of the blue cube.", SpatialRelation.LEFT_OF),
        ("Move the green cube to the right of the red cube.", SpatialRelation.RIGHT_OF),
        ("Place the yellow cube in front of the blue cube.", SpatialRelation.FRONT_OF),
        ("Move the green cube behind the yellow cube.", SpatialRelation.BEHIND),
        ("Put the blue cube on top of the red cube.", SpatialRelation.ON),
        ("Put the red cube beside the green cube.", SpatialRelation.NEXT_TO),
    ],
)
def test_parse_relational_placements_family_e(
    service: CommandService,
    text: str,
    expected_relation: SpatialRelation,
) -> None:
    res = service.process_instruction(text)
    assert res.status == ParseStatus.SUCCESS
    assert res.intent is not None
    assert res.intent.action == ActionType.MOVE_OBJECT
    assert res.intent.relation == expected_relation
    assert res.intent.destination is not None
    assert res.intent.destination.spatial_relation == expected_relation


def test_parse_directional_front_and_behind(service: CommandService) -> None:
    res_f = service.process_instruction("Move the red cube forward.")
    assert res_f.status == ParseStatus.SUCCESS
    assert res_f.intent.destination.relative_direction == RelativeDirection.FRONT

    res_b = service.process_instruction("Move the red cube backward.")
    assert res_b.status == ParseStatus.SUCCESS
    assert res_b.intent.destination.relative_direction == RelativeDirection.BEHIND


# --- C. Compound Instructions ---


def test_parse_compound_pick_and_place_family_f(service: CommandService) -> None:
    res = service.process_instruction("Pick up the yellow cube and place it inside the container.")
    assert res.status == ParseStatus.SUCCESS
    assert res.intent is not None
    assert res.intent.action == ActionType.MOVE_OBJECT
    assert res.intent.subject.category == ObjectCategory.CUBE
    assert res.intent.subject.color == ObjectColor.YELLOW
    assert res.intent.destination is not None
    assert res.intent.destination.destination_type == DestinationType.CONTAINER
    assert res.intent.relation == SpatialRelation.INSIDE


def test_parse_compound_with_fillers_and_synonyms(service: CommandService) -> None:
    res = service.process_instruction(
        "Could you please grab the blue block and then put it on top of the red block?"
    )
    assert res.status == ParseStatus.SUCCESS
    assert res.intent is not None
    assert res.intent.subject.color == ObjectColor.BLUE
    assert res.intent.destination.target_selector.color == ObjectColor.RED
    assert res.intent.relation == SpatialRelation.ON


def test_reject_conflicting_compound_subjects(service: CommandService) -> None:
    res = service.process_instruction("Pick up the red cube and place the blue cube inside the container.")
    assert res.status == ParseStatus.INVALID
    assert res.intent is None


# --- D. Validation Tests ---


def test_validation_missing_subject_and_empty_input(service: CommandService) -> None:
    assert service.process_instruction("").status == ParseStatus.INVALID
    assert service.process_instruction("Pick up the").status == ParseStatus.INVALID


def test_validation_missing_destination_requests_clarification(service: CommandService) -> None:
    res = service.process_instruction("Move the red cube.")
    assert res.status == ParseStatus.INVALID
    assert res.clarification_message is not None
    assert "where" in res.clarification_message.lower()


def test_validation_rejects_deictic_and_unsupported_commands(service: CommandService) -> None:
    res_deictic = service.process_instruction("Move it there.")
    assert res_deictic.status == ParseStatus.UNSUPPORTED

    res_unknown = service.process_instruction("Spin the robotic table around.")
    assert res_unknown.status == ParseStatus.UNSUPPORTED

    res_color = service.process_instruction("Pick up the orange cube.")
    assert res_color.status == ParseStatus.UNSUPPORTED


def test_validation_rejects_self_referential_placement(service: CommandService) -> None:
    res = service.process_instruction("Move the blue cube next to the blue cube.")
    assert res.status == ParseStatus.INVALID
    assert res.error_message is not None


def test_validation_rejects_inside_cube_and_moving_container(service: CommandService) -> None:
    res_inside_cube = service.process_instruction("Put the red cube inside the blue cube.")
    assert res_inside_cube.status == ParseStatus.INVALID

    res_move_cont = service.process_instruction("Pick up the container.")
    assert res_move_cont.status == ParseStatus.INVALID

    res_pick_all = service.process_instruction("Pick up all cubes.")
    assert res_pick_all.status == ParseStatus.UNSUPPORTED


# --- E. Entity Resolution Tests ---


def test_entity_resolution_exact_match(
    service: CommandService,
    synthetic_scene: SceneObservation,
) -> None:
    res = service.process_instruction("Pick up the red cube.", scene_observation=synthetic_scene)
    assert res.status == ParseStatus.SUCCESS
    assert res.intent.subject.resolved_object_ids == ["cube_red"]


def test_entity_resolution_missing_object_returns_not_found(
    service: CommandService,
    synthetic_scene: SceneObservation,
) -> None:
    res = service.process_instruction("Pick up the purple cube.", scene_observation=synthetic_scene)
    assert res.status == ParseStatus.NOT_FOUND
    assert res.intent is None
    assert res.error_message is not None


def test_entity_resolution_multiple_matches_returns_ambiguous(
    service: CommandService,
    synthetic_scene: SceneObservation,
) -> None:
    res = service.process_instruction("Pick up the cube.", scene_observation=synthetic_scene)
    assert res.status == ParseStatus.AMBIGUOUS
    assert res.clarification_message is not None
    assert "cube_red" in res.clarification_message


def test_entity_resolution_all_and_container_aliases(
    service: CommandService,
    synthetic_scene: SceneObservation,
) -> None:
    res = service.process_instruction("Put all blocks inside the bin.", scene_observation=synthetic_scene)
    assert res.status == ParseStatus.SUCCESS
    assert res.intent.subject.resolved_object_ids == [
        "cube_red",
        "cube_blue",
        "cube_green",
        "cube_yellow",
    ]
    assert res.intent.destination.target_selector.resolved_object_ids == ["container"]


def test_entity_resolution_preserves_nearest_and_farthest(
    service: CommandService,
    synthetic_scene: SceneObservation,
) -> None:
    res_near = service.process_instruction("Move the nearest object to the left.", scene_observation=synthetic_scene)
    assert res_near.status == ParseStatus.SUCCESS
    assert res_near.intent.subject.selection_strategy == SelectionStrategy.NEAREST
    assert res_near.intent.subject.resolved_object_ids == []

    res_far = service.process_instruction("Pick up the farthest cube.", scene_observation=synthetic_scene)
    assert res_far.status == ParseStatus.SUCCESS
    assert res_far.intent.subject.selection_strategy == SelectionStrategy.FARTHEST
    assert res_far.intent.subject.resolved_object_ids == []


def test_entity_resolution_against_live_stage2_scene(
    service: CommandService,
    live_scene_observation: SceneObservation,
) -> None:
    res = service.process_instruction(
        "Pick up the yellow cube and place it inside the container.",
        scene_observation=live_scene_observation,
    )
    assert res.status == ParseStatus.SUCCESS
    assert res.intent is not None
    assert res.intent.subject.resolved_object_ids == ["cube_yellow"]
    assert res.intent.destination is not None
    assert res.intent.destination.target_selector is not None
    assert res.intent.destination.target_selector.resolved_object_ids == ["container"]


# --- F. Serialization Tests ---


def test_parse_result_json_round_trip(
    service: CommandService,
    synthetic_scene: SceneObservation,
) -> None:
    original = service.process_instruction(
        "Move the blue cube next to the green cube.",
        scene_observation=synthetic_scene,
    )
    payload_str = original.to_json()
    parsed_json = json.loads(payload_str)
    assert parsed_json["intent"]["schema_version"] == SCHEMA_VERSION

    restored = ParseResult.from_json(payload_str)
    assert restored == original
    assert restored.intent.subject.resolved_object_ids == ["cube_blue"]
    assert restored.intent.destination.target_selector.resolved_object_ids == ["cube_green"]


def test_normalizer_preserves_in_front_of_phrase(normalizer: InstructionNormalizer) -> None:
    res = normalizer.normalize("Move the red cube in front of the green cube")
    assert res.normalized_instruction == "move red cube in front of green cube"


def test_parse_world_reference_frame_override(service: CommandService) -> None:
    res = service.process_instruction("Move the red cube to the right in world coordinates.")
    assert res.status == ParseStatus.SUCCESS
    assert res.intent is not None
    assert res.intent.destination is not None
    assert res.intent.destination.reference_frame == ReferenceFrame.WORLD
    assert res.intent.destination.relative_direction == RelativeDirection.RIGHT


def test_entity_resolution_ambiguous_duplicate_color_cubes(service: CommandService) -> None:
    dup_scene = SceneObservation(
        timestamp=0.5,
        image_width=640,
        image_height=480,
        processing_time_ms=20.0,
        objects=[
            ObjectDetection("cube_red", "cube", "RED", (10, 10, 20, 20), (20.0, 20.0), (0.4, -0.2, 0.025), 400, 0.8),
            ObjectDetection("cube_red_2", "cube", "RED", (50, 10, 20, 20), (60.0, 20.0), (0.5, -0.1, 0.025), 400, 0.8),
        ],
    )
    res_ambig = service.process_instruction("Pick up the red cube.", scene_observation=dup_scene)
    assert res_ambig.status == ParseStatus.AMBIGUOUS
    assert "cube_red" in (res_ambig.clarification_message or "")
    assert "cube_red_2" in (res_ambig.clarification_message or "")

    res_nearest = service.process_instruction("Pick up the nearest red cube.", scene_observation=dup_scene)
    assert res_nearest.status == ParseStatus.SUCCESS
    assert res_nearest.intent.subject.selection_strategy == SelectionStrategy.NEAREST


def test_entity_resolution_missing_container_returns_not_found(service: CommandService) -> None:
    no_container_scene = SceneObservation(
        timestamp=0.5,
        image_width=640,
        image_height=480,
        processing_time_ms=20.0,
        objects=[
            ObjectDetection("cube_red", "cube", "RED", (10, 10, 20, 20), (20.0, 20.0), (0.4, -0.2, 0.025), 400, 0.8),
        ],
    )
    res = service.process_instruction("Put the red cube inside the container.", scene_observation=no_container_scene)
    assert res.status == ParseStatus.NOT_FOUND
