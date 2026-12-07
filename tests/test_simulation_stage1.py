"""Stage 1 headless simulation tests for RoboMind AI."""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np
import pytest

from simulation import (
    ARM_ACTUATOR_NAMES,
    ARM_JOINT_NAMES,
    DEFAULT_CUBE_NAMES,
    FINGER_JOINT_NAMES,
    GRIPPER_ACTUATOR_NAME,
    ModelLoadError,
    ObjectNotFoundError,
    RoboMindEnvironment,
    SimulationRunner,
    load_simulation,
    load_stage1_config,
    verify_panda_assets,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def runner() -> SimulationRunner:
    """Create a fresh headless SimulationRunner initialized at the home keyframe."""
    config = load_stage1_config(root_dir=PROJECT_ROOT)
    return SimulationRunner(config=config)


def test_official_panda_assets_exist() -> None:
    """1. Official Franka Panda model files and all referenced meshes exist."""
    panda_dir = PROJECT_ROOT / "assets" / "robots" / "franka_emika_panda"
    verified_meshes = verify_panda_assets(panda_dir)
    assert (panda_dir / "panda.xml").is_file()
    assert (panda_dir / "scene.xml").is_file()
    assert (panda_dir / "LICENSE").is_file()
    assert (panda_dir / "README.md").is_file()
    assert len(verified_meshes) >= 60


def test_mjcf_environment_loads_successfully() -> None:
    """2. RoboMind MJCF scene loads cleanly into MjModel and MjData."""
    config = load_stage1_config(root_dir=PROJECT_ROOT)
    loaded = load_simulation(config=config)
    assert loaded.model is not None
    assert loaded.data is not None
    assert loaded.scene_path.name == "robomind_scene.xml"
    assert loaded.model.nq >= 9 + 4 * 7


def test_missing_scene_raises_model_load_error(tmp_path: Path) -> None:
    """Invalid or missing scene path raises ModelLoadError cleanly."""
    with pytest.raises(ModelLoadError):
        load_simulation(scene_path=tmp_path / "nonexistent.xml")


def test_robot_contains_expected_arm_and_gripper_joints(runner: SimulationRunner) -> None:
    """3. Franka Panda model exposes all 7 arm joints and 2 finger joints plus actuators."""
    robot = runner.env.robot
    assert robot.arm_joint_names == ARM_JOINT_NAMES
    assert robot.finger_joint_names == FINGER_JOINT_NAMES
    assert robot.arm_actuator_names == ARM_ACTUATOR_NAMES
    assert robot.gripper_actuator_name == GRIPPER_ACTUATOR_NAME
    assert len(robot.arm_joint_ids) == 7
    assert len(robot.finger_joint_ids) == 2
    assert len(robot.arm_actuator_ids) == 7


def test_robot_home_keyframe_initialized_correctly(runner: SimulationRunner) -> None:
    """4. Robot starts at the official Panda home keyframe qpos and ctrl."""
    expected_home_arm = np.array([0.0, 0.0, 0.0, -1.57079, 0.0, 1.57079, -0.7853])
    expected_home_fingers = np.array([0.04, 0.04])

    assert np.allclose(runner.env.get_arm_qpos(), expected_home_arm, atol=1e-2)
    assert np.allclose(runner.env.get_finger_qpos(), expected_home_fingers, atol=5e-3)
    assert np.allclose(
        runner.data.ctrl[list(runner.env.robot.arm_actuator_ids)],
        expected_home_arm,
        atol=1e-5,
    )
    assert runner.data.ctrl[runner.env.robot.gripper_actuator_id] == pytest.approx(255.0)


def test_named_objects_and_camera_can_be_located(runner: SimulationRunner) -> None:
    """5, 6, 7. Named cubes, container, table, and overview camera are locatable."""
    env = runner.env
    assert env.get_cube_names() == DEFAULT_CUBE_NAMES
    cubes = env.get_all_cube_states()
    assert set(cubes.keys()) == {"cube_red", "cube_blue", "cube_green", "cube_yellow"}
    for state in cubes.values():
        assert state.is_dynamic is True
        assert state.position.shape == (3,)

    container = env.get_container_state()
    assert container.name == "container"
    assert container.is_dynamic is False
    assert container.position.shape == (3,)

    cam_id = env.get_camera_id("overview")
    assert cam_id >= 0

    with pytest.raises(ObjectNotFoundError):
        env.get_cube_state("cube_nonexistent")


def test_simulation_advances_and_remains_finite(runner: SimulationRunner) -> None:
    """8 & 9. Simulation advances for multiple physics steps and all values remain finite."""
    initial_time = runner.simulation_time
    state = runner.run_headless(num_steps=300)

    assert state.step_count == 300
    assert state.time > initial_time
    assert state.is_finite is True
    assert np.isfinite(runner.data.qpos).all()
    assert np.isfinite(runner.data.qvel).all()
    assert np.isfinite(runner.data.xpos).all()


def test_actuator_controls_respect_valid_limits(runner: SimulationRunner) -> None:
    """10. Actuator control helpers clamp or reject out-of-range targets."""
    # Clamping out-of-range values stays strictly within ctrlrange
    extreme_targets = [100.0, -100.0, 100.0, 100.0, -100.0, -100.0, 100.0]
    applied = runner.set_arm_joint_targets(extreme_targets, clamp=True)
    for val, (low, high) in zip(applied, runner.env.robot.arm_ctrl_ranges):
        assert low <= val <= high

    gripper_applied = runner.set_gripper_target(999.0, clamp=True)
    g_low, g_high = runner.env.robot.gripper_ctrl_range
    assert g_low <= gripper_applied <= g_high

    with pytest.raises(ValueError):
        runner.set_single_arm_joint_target(0, 50.0, clamp=False)


def test_free_cube_falls_under_gravity_and_settles_on_tabletop(runner: SimulationRunner) -> None:
    """11 & 12. A free cube falls under gravity and settles on the table without tunneling."""
    env = runner.env
    table_top_z = env.get_table_top_z()
    drop_height = 0.30
    env.set_cube_pose("cube_blue", (0.56, -0.14, table_top_z + drop_height))

    initial_z = env.get_cube_state("cube_blue").position[2]
    # Step briefly to verify downward fall
    runner.step(num_steps=40)
    mid_z = env.get_cube_state("cube_blue").position[2]
    assert mid_z < initial_z

    # Step long enough to land and settle on tabletop (5 cm cube -> center at table_top_z + 0.025)
    runner.step_for_duration(1.2)
    settled = env.get_cube_state("cube_blue")
    expected_settled_z = table_top_z + 0.025
    assert abs(settled.position[2] - expected_settled_z) < 0.005
    assert np.linalg.norm(settled.linear_velocity) < 0.05


def test_container_holds_dropped_cube(runner: SimulationRunner) -> None:
    """Container base and walls keep a dropped cube resting inside the container."""
    env = runner.env
    container_pos = env.get_container_state().position
    # Drop green cube slightly above the container center (base thickness is 0.010 m)
    env.set_cube_pose("cube_green", (container_pos[0], container_pos[1], 0.15))
    runner.step_for_duration(1.0)

    cube_pos = env.get_cube_state("cube_green").position
    # Base top is at 0.010 m + half cube 0.025 m = 0.035 m
    assert abs(cube_pos[2] - 0.035) < 0.005
    assert abs(cube_pos[0] - container_pos[0]) < 0.08
    assert abs(cube_pos[1] - container_pos[1]) < 0.08


def test_simulation_can_be_reset(runner: SimulationRunner) -> None:
    """13. Environment reset restores time, step count, home joint pose, and cube positions."""
    env = runner.env
    initial_cube_pos = env.get_cube_state("cube_red").position.copy()

    runner.set_single_arm_joint_target(0, 0.45, clamp=True)
    env.set_cube_pose("cube_red", (0.50, 0.0, 0.25))
    runner.step(num_steps=150)

    reset_state = runner.reset()
    assert reset_state.step_count == 0
    assert reset_state.time == pytest.approx(0.0, abs=1e-9)
    assert np.allclose(
        reset_state.arm_qpos,
        np.array(env.robot.home_arm_qpos),
        atol=1e-4,
    )
    assert np.allclose(reset_state.cubes["cube_red"].position, initial_cube_pos, atol=1e-4)
