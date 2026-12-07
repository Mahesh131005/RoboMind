"""Stage 2 camera-based computer vision and perception tests for RoboMind AI."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from perception import (
    CameraCaptureError,
    ColorDetection,
    ColorObjectDetector,
    DetectionError,
    LocalizationConfig,
    LocalizationError,
    MuJoCoCamera,
    SceneObservation,
    SceneUnderstanding,
    annotate_scene,
    camera_to_world_coords,
    convert_mujoco_depth_to_meters,
    pixel_to_camera_coords,
    pixel_to_world_coords,
    render_depth_colormap,
    save_stage2_artifacts,
)
from simulation import SimulationRunner, load_stage1_config


PROJECT_ROOT = Path(__file__).resolve().parent.parent
PERCEPTION_CFG_PATH = PROJECT_ROOT / "configs" / "perception_config.json"


@pytest.fixture(scope="module")
def settled_observation() -> tuple[SimulationRunner, object, SceneUnderstanding, SceneObservation]:
    """Run headless physics settle once and capture RGB-D + perception outputs."""
    runner = SimulationRunner(config=load_stage1_config(root_dir=PROJECT_ROOT))
    runner.run_headless(num_steps=100)

    with MuJoCoCamera(
        runner.model,
        runner.data,
        camera_name="overview",
        width=640,
        height=480,
    ) as cam:
        cam_obs = cam.capture_observation()

    scene_model = SceneUnderstanding(config_path=PERCEPTION_CFG_PATH)
    scene_obs = scene_model.detect_scene(
        rgb=cam_obs.rgb,
        depth=cam_obs.depth,
        camera_parameters=cam_obs.camera_params,
        timestamp=cam_obs.timestamp,
    )
    return runner, cam_obs, scene_model, scene_obs


# --- A. Camera Tests ---


def test_camera_rgb_and_depth_valid_and_synchronized(settled_observation) -> None:
    """RGB and metric depth frames are valid, finite, and have matching 640x480 dimensions."""
    _, cam_obs, _, _ = settled_observation
    rgb = cam_obs.rgb
    depth = cam_obs.depth
    params = cam_obs.camera_params

    assert rgb.shape == (480, 640, 3)
    assert rgb.dtype == np.uint8
    assert int(rgb.max()) > int(rgb.min())

    assert depth.shape == (480, 640)
    assert depth.dtype == np.float32
    assert np.isfinite(depth).all()
    assert float(depth.min()) > 0.0

    assert params.width == 640
    assert params.height == 480
    assert params.fx > 0.0 and params.fy > 0.0
    assert params.cx == pytest.approx(320.0)
    assert params.cy == pytest.approx(240.0)
    assert np.allclose(
        params.camera_rotation_world @ params.camera_rotation_world.T,
        np.eye(3),
        atol=1e-5,
    )


def test_depth_conversion_and_invalid_camera_errors(settled_observation) -> None:
    """Verify depth conversion rejects NaNs and supports normalized z-buffer linearization."""
    runner, cam_obs, _, _ = settled_observation
    params = cam_obs.camera_params

    # Normalized [0, 1] buffer at 0.0 -> z_near, 1.0 -> z_far.
    norm_buf = np.array([[0.0, 1.0]], dtype=np.float32)
    converted = convert_mujoco_depth_to_meters(
        norm_buf, z_near=params.z_near, z_far=params.z_far, is_normalized_buffer=True
    )
    assert converted[0, 0] == pytest.approx(params.z_near, rel=1e-4)
    assert converted[0, 1] == pytest.approx(params.z_far, rel=1e-4)

    with pytest.raises(CameraCaptureError):
        convert_mujoco_depth_to_meters(np.array([[np.nan]], dtype=np.float32), 0.01, 50.0)

    with pytest.raises(CameraCaptureError):
        MuJoCoCamera(runner.model, runner.data, camera_name="nonexistent_cam")


# --- B. Detection Tests ---


def test_all_four_cubes_and_container_detected_without_duplicates(settled_observation) -> None:
    """All four cube colors and the purple container are detected with exactly one entry each."""
    _, cam_obs, _, scene_obs = settled_observation
    detector = ColorObjectDetector()
    raw_detections = detector.detect(cam_obs.rgb)

    colors = [d.color for d in raw_detections]
    categories = [d.category for d in raw_detections]
    assert len(raw_detections) == 5
    assert sorted(colors) == ["BLUE", "GREEN", "PURPLE", "RED", "YELLOW"]
    assert categories.count("cube") == 4
    assert categories.count("container") == 1

    # SceneObservation matches 1:1 with no duplicate cubes.
    assert [o.object_id for o in scene_obs.objects] == [
        "cube_red",
        "cube_blue",
        "cube_green",
        "cube_yellow",
        "container",
    ]
    for obj in scene_obs.objects:
        assert 0.0 < obj.detection_score <= 1.0
        assert obj.mask_area >= 60


def test_invalid_images_handled_gracefully() -> None:
    """Invalid image inputs raise DetectionError; blank valid images return empty detections."""
    detector = ColorObjectDetector()

    with pytest.raises(DetectionError):
        detector.detect(np.zeros((480, 640), dtype=np.uint8))  # missing channel dim

    with pytest.raises(DetectionError):
        detector.detect(np.zeros((480, 640, 3), dtype=np.float32))  # wrong dtype

    blank_rgb = np.zeros((480, 640, 3), dtype=np.uint8)
    assert detector.detect(blank_rgb) == []


# --- C. Localization Tests ---


def test_pixel_and_camera_to_world_transformations(settled_observation) -> None:
    """Verify exact MuJoCo pinhole projection and camera-to-world frame transforms."""
    _, cam_obs, _, _ = settled_observation
    params = cam_obs.camera_params

    # Optical center along -Z_cam at distance 2.0 m.
    pt_cam = pixel_to_camera_coords(params.cx, params.cy, 2.0, params)
    assert np.allclose(pt_cam, np.array([0.0, 0.0, -2.0]), atol=1e-6)

    origin_world = camera_to_world_coords(np.array([0.0, 0.0, 0.0]), params)
    assert np.allclose(origin_world, params.camera_position_world, atol=1e-6)

    # Round-trip known 3D world point -> pixel -> world.
    target_world = np.array([0.44, -0.20, 0.025], dtype=np.float64)
    p_cam_true = params.camera_rotation_world.T @ (target_world - params.camera_position_world)
    depth_true = -p_cam_true[2]
    u = params.cx + params.fx * (p_cam_true[0] / depth_true)
    v = params.cy - params.fy * (p_cam_true[1] / depth_true)

    reconstructed = pixel_to_world_coords(u, v, depth_true, params)
    assert np.allclose(reconstructed, target_world, atol=1e-6)


def test_invalid_depth_is_rejected(settled_observation) -> None:
    """Non-positive or non-finite depth values raise LocalizationError."""
    _, cam_obs, _, _ = settled_observation
    params = cam_obs.camera_params

    with pytest.raises(LocalizationError):
        pixel_to_world_coords(320.0, 240.0, -1.0, params)

    with pytest.raises(LocalizationError):
        pixel_to_world_coords(320.0, 240.0, np.nan, params)

    # SceneUnderstanding skips detections with invalid depth without crashing.
    bad_depth = np.full_like(cam_obs.depth, np.nan)
    scene_model = SceneUnderstanding(config_path=PERCEPTION_CFG_PATH)
    obs = scene_model.detect_scene(cam_obs.rgb, bad_depth, params)
    assert obs.objects == []


def test_localization_accuracy_against_ground_truth(settled_observation) -> None:
    """Evaluate camera-estimated 3D positions against MuJoCo ground truth (< 5 cm XY error)."""
    runner, _, scene_model, scene_obs = settled_observation

    xy_errors: list[float] = []
    for gt_name, gt_state in runner.env.get_all_cube_states().items():
        color = gt_name.replace("cube_", "").upper()
        det = scene_model.find_object(color, scene_obs)
        assert det is not None, f"Missing detection for {gt_name}"

        est_pos = np.array(det.position_world, dtype=np.float64)
        gt_pos = gt_state.position
        xy_err = float(np.linalg.norm(est_pos[:2] - gt_pos[:2]))
        z_err = float(abs(est_pos[2] - gt_pos[2]))
        xy_errors.append(xy_err)

        assert xy_err <= 0.05, f"{gt_name} XY localization error {xy_err:.4f} m exceeds 0.05 m"
        assert z_err <= 0.02, f"{gt_name} Z localization error {z_err:.4f} m exceeds 0.02 m"

    mean_xy_err = float(np.mean(xy_errors))
    assert mean_xy_err <= 0.05, f"Mean cube XY error {mean_xy_err:.4f} m exceeds 0.05 m"

    container_det = scene_model.find_object("CONTAINER", scene_obs)
    assert container_det is not None
    gt_cont = runner.env.get_container_state().position
    cont_xy_err = float(np.linalg.norm(np.array(container_det.position_world[:2]) - gt_cont[:2]))
    assert cont_xy_err <= 0.05, f"Container XY error {cont_xy_err:.4f} m exceeds 0.05 m"


# --- D. Scene Understanding & Visualization Tests ---


def test_scene_observation_serialization_and_missing_queries(settled_observation) -> None:
    """SceneObservation serializes cleanly to JSON and handles missing queries gracefully."""
    _, _, scene_model, scene_obs = settled_observation

    assert scene_obs.image_width == 640
    assert scene_obs.image_height == 480
    assert scene_obs.processing_time_ms > 0.0

    parsed = json.loads(scene_obs.to_json())
    assert parsed["object_count"] == 5
    assert len(parsed["objects"]) == 5

    assert scene_model.find_object("ORANGE", scene_obs) is None
    assert len(scene_model.find_objects_by_category("cube", scene_obs)) == 4
    assert scene_model.find_objects_by_category("unknown", scene_obs) == []
    assert "cube_red" in scene_model.get_scene_summary(scene_obs)


def test_visualization_and_artifact_saving(settled_observation, tmp_path: Path) -> None:
    """Annotated RGB, depth colormap, and JSON artifacts save cleanly."""
    _, cam_obs, _, scene_obs = settled_observation

    depth_vis = render_depth_colormap(cam_obs.depth)
    assert depth_vis.shape == cam_obs.rgb.shape
    assert depth_vis.dtype == np.uint8

    annotated = annotate_scene(cam_obs.rgb, scene_obs)
    assert annotated.shape == cam_obs.rgb.shape
    assert annotated.dtype == np.uint8

    paths = save_stage2_artifacts(
        cam_obs.rgb,
        cam_obs.depth,
        annotated,
        scene_obs,
        output_dir=tmp_path,
    )
    for key in ("rgb", "depth_visualization", "annotated_rgb", "scene_json"):
        assert paths[key].is_file()
        assert paths[key].stat().st_size > 0
