"""Stage 5B.1 hardening tests for multi-object container manipulation reliability."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from language import CommandService
from perception import MuJoCoCamera, SceneUnderstanding
from planning import (
    ContainerSlotAllocator,
    PlanningConfig,
    RobotPlanningState,
    create_plan,
)
from robotics import (
    GraspConfig,
    GraspPlanner,
    ManipulationService,
    PlanExecutor,
    read_robot_state,
)
from simulation import SimulationRunner, load_stage1_config

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ROBOTICS_CFG = PROJECT_ROOT / "configs" / "robotics_config.json"
PERCEPTION_CFG = PROJECT_ROOT / "configs" / "perception_config.json"
LANGUAGE_CFG = PROJECT_ROOT / "configs" / "language_config.json"
PLANNING_CFG = PROJECT_ROOT / "configs" / "planning_config.json"


@pytest.fixture
def manip_env():
    runner = SimulationRunner(config=load_stage1_config(root_dir=PROJECT_ROOT))
    runner.run_headless(num_steps=80)
    camera = MuJoCoCamera(runner.model, runner.data, camera_name="overview", width=640, height=480)
    scene_model = SceneUnderstanding(config_path=PERCEPTION_CFG)
    service = ManipulationService(
        runner.model,
        runner.data,
        camera=camera,
        scene_understanding=scene_model,
        config_path=ROBOTICS_CFG,
    )
    executor = PlanExecutor(service)
    yield runner, camera, scene_model, service, executor
    service.close()
    camera.close()


def test_finger_housing_collision_envelope_across_all_four_slots() -> None:
    plan_cfg = PlanningConfig.from_json(PLANNING_CFG)
    grasp_cfg = GraspConfig.from_json(ROBOTICS_CFG)
    gp = GraspPlanner(grasp_cfg)

    # Test under both nominal (0.480, 0.280) and observed Stage 2 offset (0.4842, 0.2731).
    for cx, cy in ((0.480, 0.280), (0.4842, 0.2731)):
        allocator = ContainerSlotAllocator((cx, cy), plan_cfg)
        assert allocator.capacity == 4
        slots = [allocator.allocate_next_slot() for _ in range(4)]
        assert all(s is not None for s in slots)

        release_w = grasp_cfg.cube_size_m + grasp_cfg.place_release_open_margin_m
        assert release_w == pytest.approx(0.056)

        for sx, sy, sz in slots:
            assert sx is not None and sy is not None and sz is not None
            yaw = gp.compute_container_placement_yaw((sx, sy), (cx, cy))
            assert abs(yaw) == pytest.approx(0.25 * math.pi)
            env = gp.evaluate_container_release_envelope(
                target_center_world=(sx, sy, sz),
                container_center_xy=(cx, cy),
                yaw_rad=yaw,
                release_width_m=release_w,
            )
            assert env.within_container_bounds is True
            assert env.min_wall_clearance_m > 0.010
            assert env.housing_wall_top_clearance_m >= 0.003


def test_orthogonal_yaw_would_have_smaller_wall_clearance_than_radial_yaw() -> None:
    plan_cfg = PlanningConfig.from_json(PLANNING_CFG)
    grasp_cfg = GraspConfig.from_json(ROBOTICS_CFG)
    gp = GraspPlanner(grasp_cfg)
    allocator = ContainerSlotAllocator((0.4842, 0.2731), plan_cfg)
    slot = allocator.allocate_next_slot()
    assert slot is not None

    # Compare axis-aligned yaw=0 with legacy open=0.062 vs radial yaw=+-pi/4 with 0.056.
    ortho_env = gp.evaluate_container_release_envelope(
        slot, (0.4842, 0.2731), yaw_rad=0.0, release_width_m=0.062
    )
    radial_yaw = gp.compute_container_placement_yaw(slot[:2], (0.4842, 0.2731))
    radial_env = gp.evaluate_container_release_envelope(
        slot, (0.4842, 0.2731), yaw_rad=radial_yaw, release_width_m=0.056
    )
    assert radial_env.min_wall_clearance_m > ortho_env.min_wall_clearance_m + 0.010


def test_all_four_container_slots_have_cube_and_finger_separation() -> None:
    plan_cfg = PlanningConfig.from_json(PLANNING_CFG)
    allocator = ContainerSlotAllocator((0.48, 0.28), plan_cfg)
    slots = [allocator.allocate_next_slot() for _ in range(4)]
    assert len(slots) == 4 and all(s is not None for s in slots)

    rotated_diag = plan_cfg.environment.cube_size_m * math.sqrt(2.0)
    for i in range(4):
        for j in range(i + 1, 4):
            dist_xy = math.hypot(slots[i][0] - slots[j][0], slots[i][1] - slots[j][1])
            assert dist_xy - rotated_diag >= 0.010


def test_approach_release_retreat_and_yaw_rotation_matrix() -> None:
    gp = GraspPlanner(GraspConfig.from_json(ROBOTICS_CFG))
    assert gp.config.place_release_open_margin_m == pytest.approx(0.006)
    assert gp.config.place_release_clearance_z_m == pytest.approx(0.011)

    transit, release, retreat = gp.compute_place_hand_poses((0.48, 0.28, 0.035))
    assert transit[2] > retreat[2] > release[2]
    assert (release[2] - gp.config.hand_to_housing_bottom_z_m) > 0.075

    base_rot = np.diag([1.0, -1.0, -1.0])
    rot_45 = gp.rotation_with_yaw(base_rot, math.pi / 4.0)
    assert np.allclose(rot_45 @ rot_45.T, np.eye(3), atol=1e-9)
    assert np.linalg.det(rot_45) == pytest.approx(1.0)
    assert rot_45[:, 2] == pytest.approx(base_rot[:, 2])


def test_plan_executor_multi_cube_reobserves_and_stops_cleanly_on_forced_failure(manip_env) -> None:
    runner, camera, scene_model, service, executor = manip_env
    cam_obs = camera.capture_observation()
    scene_obs = scene_model.detect_scene(
        cam_obs.rgb, cam_obs.depth, cam_obs.camera_params, cam_obs.timestamp
    )
    cmd = CommandService(config_path=LANGUAGE_CFG)
    ee = read_robot_state(runner.model, runner.data).end_effector_position
    plan = create_plan(
        cmd.process_instruction("Put all cubes inside the container", scene_observation=scene_obs),
        scene_obs,
        RobotPlanningState((float(ee[0]), float(ee[1]), float(ee[2])), camera_params=cam_obs.camera_params),
        PlanningConfig.from_json(PLANNING_CFG),
    )

    cap_calls = 0
    orig_cap = service.capture_scene_observation

    def tracked_capture():
        nonlocal cap_calls
        cap_calls += 1
        return orig_cap()

    orig_pick_and_place = service.pick_and_place
    call_idx = 0

    def fail_on_second_task(*args, **kwargs):
        nonlocal call_idx
        call_idx += 1
        if call_idx == 2:
            # Verify radial yaw was computed and passed for container placement task_02.
            assert abs(kwargs.get("place_yaw_rad", 0.0)) == pytest.approx(0.25 * math.pi)
            res = orig_pick_and_place(*args, **kwargs)
            return type(res)(**{**res.to_dict(), "success": False, "status": "FAILED", "reason": "Injected failure"})
        return orig_pick_and_place(*args, **kwargs)

    service.capture_scene_observation = tracked_capture
    service.pick_and_place = fail_on_second_task

    exec_res = executor.execute_plan(plan, initial_observation=scene_obs, save_log=False)
    assert exec_res.success is False
    assert exec_res.status == "PARTIAL"
    assert exec_res.completed_tasks == 1
    assert len(exec_res.task_results) == 2
    assert cap_calls >= 3


def test_end_to_end_put_all_cubes_inside_container_full_success(manip_env, tmp_path: Path) -> None:
    runner, camera, scene_model, _, executor = manip_env
    cam_obs = camera.capture_observation()
    scene_obs = scene_model.detect_scene(
        cam_obs.rgb, cam_obs.depth, cam_obs.camera_params, cam_obs.timestamp
    )
    cmd = CommandService(config_path=LANGUAGE_CFG)
    parse_res = cmd.process_instruction("Put all cubes inside the container", scene_observation=scene_obs)
    ee = read_robot_state(runner.model, runner.data).end_effector_position
    plan = create_plan(
        parse_res,
        scene_obs,
        RobotPlanningState((float(ee[0]), float(ee[1]), float(ee[2])), camera_params=cam_obs.camera_params),
        PlanningConfig.from_json(PLANNING_CFG),
    )

    exec_res = executor.execute_plan(plan, initial_observation=scene_obs, save_log=True, log_dir=tmp_path)
    assert exec_res.success is True
    assert exec_res.status == "SUCCESS"
    assert exec_res.completed_tasks == 4
    assert exec_res.total_tasks == 4
    assert len(exec_res.completed_actions) == 36
    assert exec_res.reason is None

    for tr in exec_res.task_results:
        r = tr["result"]
        assert r["success"] is True
        assert r["status"] == "SUCCESS"
        assert r["grasp_verified"] is True
        assert r["placement_verified"] is True
        assert r["contact_events"] == []

    # Independent MuJoCo ground-truth verification (strictly evaluation-only).
    gt_positions = []
    for cid in ("cube_red", "cube_blue", "cube_green", "cube_yellow"):
        pos = runner.env.get_cube_state(cid).position
        assert 0.380 <= pos[0] <= 0.580
        assert 0.180 <= pos[1] <= 0.380
        assert 0.025 <= pos[2] <= 0.050
        gt_positions.append(pos[:2])

    for i in range(4):
        for j in range(i + 1, 4):
            assert float(np.linalg.norm(gt_positions[i] - gt_positions[j])) >= 0.065
