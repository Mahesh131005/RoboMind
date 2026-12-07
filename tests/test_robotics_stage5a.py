"""Stage 5A Robot Motion Control, Inverse Kinematics, Trajectory, and Safety tests."""

from __future__ import annotations

import mujoco
import numpy as np
import pytest

from robotics import (
    ARM_ACTUATOR_NAMES,
    ARM_JOINT_NAMES,
    FINGER_JOINT_NAMES,
    GRIPPER_ACTUATOR_NAME,
    DampedLeastSquaresIKSolver,
    IKConfig,
    JointTrajectory,
    MotionExecutionService,
    RobotController,
    RobotStateError,
    SafetyMonitor,
    TrajectoryConfig,
    TrajectoryGenerationError,
    compute_orientation_error_vector,
    forward_kinematics,
    generate_cartesian_trajectory,
    generate_joint_trajectory,
    get_end_effector_pose,
    inspect_robot_kinematics,
    read_robot_state,
    validate_trajectory,
)
from simulation import SimulationRunner, load_stage1_config


@pytest.fixture
def sim_runner() -> SimulationRunner:
    return SimulationRunner(config=load_stage1_config())


# --- A. Robot State & Forward Kinematics Tests ---


def test_inspect_robot_kinematics_mappings(sim_runner: SimulationRunner) -> None:
    kin = inspect_robot_kinematics(sim_runner.model)
    assert kin.arm_joint_names == ARM_JOINT_NAMES
    assert kin.finger_joint_names == FINGER_JOINT_NAMES
    assert kin.arm_actuator_names == ARM_ACTUATOR_NAMES
    assert kin.gripper_actuator_name == GRIPPER_ACTUATOR_NAME
    assert kin.arm_joint_limits.shape == (7, 2)
    assert kin.arm_ctrl_ranges.shape == (7, 2)
    assert kin.end_effector_body_name == "hand"
    assert kin.base_body_name == "link0"


def test_read_robot_state_and_end_effector_pose(sim_runner: SimulationRunner) -> None:
    state = read_robot_state(sim_runner.model, sim_runner.data)
    assert state.joint_positions.shape == (7,)
    assert state.joint_velocities.shape == (7,)
    assert state.end_effector_position.shape == (3,)
    assert state.end_effector_orientation.shape == (3, 3)
    assert state.end_effector_quaternion.shape == (4,)
    assert state.end_effector_velocity.shape == (6,)
    assert state.gripper_state.shape == (2,)
    assert np.isfinite(state.end_effector_position).all()
    assert np.allclose(state.end_effector_position, np.array([0.55456, 0.0, 0.62419]), atol=1e-3)

    pos, rot = get_end_effector_pose(sim_runner.model, sim_runner.data)
    assert np.allclose(pos, state.end_effector_position)
    assert np.allclose(rot @ rot.T, np.eye(3), atol=1e-5)


def test_forward_kinematics_does_not_mutate_live_data(sim_runner: SimulationRunner) -> None:
    before_qpos = sim_runner.data.qpos.copy()
    test_q = np.array([0.3, -0.3, 0.2, -1.8, 0.1, 1.7, -0.5], dtype=np.float64)
    pos, mat, quat = forward_kinematics(sim_runner.model, test_q)
    assert pos.shape == (3,) and mat.shape == (3, 3) and quat.shape == (4,)
    assert np.allclose(sim_runner.data.qpos, before_qpos)


def test_read_robot_state_rejects_non_finite_data(sim_runner: SimulationRunner) -> None:
    sim_runner.data.qpos[0] = float("nan")
    with pytest.raises(RobotStateError):
        read_robot_state(sim_runner.model, sim_runner.data)


# --- B. Inverse Kinematics Tests ---


def test_ik_home_position_converges_immediately(sim_runner: SimulationRunner) -> None:
    state = read_robot_state(sim_runner.model, sim_runner.data)
    solver = DampedLeastSquaresIKSolver(sim_runner.model)
    res = solver.solve(
        target_position=state.end_effector_position,
        initial_qpos=state.joint_positions,
        target_orientation=state.end_effector_orientation,
    )
    assert res.success is True
    assert res.position_error_m <= 1e-3
    assert res.orientation_error_rad <= 1e-2


def test_ik_nearby_reachable_targets_position_and_pose(sim_runner: SimulationRunner) -> None:
    state = read_robot_state(sim_runner.model, sim_runner.data)
    solver = DampedLeastSquaresIKSolver(sim_runner.model)
    live_q_before = sim_runner.data.qpos.copy()

    targets = (
        np.array([0.48, 0.12, 0.48]),
        np.array([0.52, -0.14, 0.45]),
        np.array([0.60, 0.05, 0.52]),
    )
    for tgt in targets:
        res_pose = solver.solve(tgt, state.joint_positions, target_orientation=state.end_effector_orientation)
        assert res_pose.success is True
        assert res_pose.position_error_m <= 0.005
        assert res_pose.orientation_error_rad <= 0.05

        res_pos = solver.solve(tgt, state.joint_positions, target_orientation=None)
        assert res_pos.success is True
        assert res_pos.position_error_m <= 0.005

    # Live simulation state must remain completely untouched by IK solving.
    assert np.allclose(sim_runner.data.qpos, live_q_before)


def test_ik_respects_joint_limits(sim_runner: SimulationRunner) -> None:
    state = read_robot_state(sim_runner.model, sim_runner.data)
    solver = DampedLeastSquaresIKSolver(sim_runner.model)
    res = solver.solve(
        target_position=np.array([0.45, -0.20, 0.38]),
        initial_qpos=state.joint_positions,
        target_orientation=state.end_effector_orientation,
    )
    assert res.success is True
    low = solver.kinematics.arm_joint_limits[:, 0]
    high = solver.kinematics.arm_joint_limits[:, 1]
    assert np.all(res.joint_positions >= low - 1e-9)
    assert np.all(res.joint_positions <= high + 1e-9)


def test_ik_rejects_invalid_and_unreachable_targets(sim_runner: SimulationRunner) -> None:
    state = read_robot_state(sim_runner.model, sim_runner.data)
    solver = DampedLeastSquaresIKSolver(sim_runner.model)

    with pytest.raises(ValueError):
        solver.solve(np.array([np.nan, 0.0, 0.5]), state.joint_positions)

    unreachable = solver.solve(
        target_position=np.array([2.5, 0.0, 0.5]),
        initial_qpos=state.joint_positions,
    )
    assert unreachable.success is False
    assert unreachable.position_error_m > 0.5


def test_ik_handles_near_singular_configuration_safely(sim_runner: SimulationRunner) -> None:
    # Near-straight elbow / collinear wrist alignment (joint4 close to upper limit -0.0698)
    kin = inspect_robot_kinematics(sim_runner.model)
    near_singular_q = np.array([0.0, 0.0, 0.0, -0.15, 0.0, 1.57, -0.785], dtype=np.float64)
    pos, rot, _ = forward_kinematics(sim_runner.model, near_singular_q, kinematics=kin)
    solver = DampedLeastSquaresIKSolver(sim_runner.model, kinematics=kin)

    # Adaptive damping enables position convergence cleanly out of a near-singular alignment.
    res = solver.solve(pos + np.array([0.06, 0.04, -0.06]), near_singular_q, target_orientation=None)
    assert np.isfinite(res.joint_positions).all()
    assert res.success is True
    assert res.position_error_m <= 0.005

    # Right against the elbow singularity, solver must remain finite and respect joint limits.
    edge_q = np.array([0.0, 0.0, 0.0, -0.07, 0.0, 1.57, -0.785], dtype=np.float64)
    edge_pos, edge_rot, _ = forward_kinematics(sim_runner.model, edge_q, kinematics=kin)
    edge_res = solver.solve(edge_pos + np.array([-0.05, 0.05, -0.05]), edge_q, target_orientation=edge_rot)
    assert np.isfinite(edge_res.joint_positions).all()
    assert np.all(edge_res.joint_positions >= kin.arm_joint_limits[:, 0] - 1e-9)
    assert np.all(edge_res.joint_positions <= kin.arm_joint_limits[:, 1] + 1e-9)


def test_orientation_error_vector_math() -> None:
    eye = np.eye(3)
    assert np.allclose(compute_orientation_error_vector(eye, eye), np.zeros(3))
    theta = 0.25
    rot_z = np.array(
        [[np.cos(theta), -np.sin(theta), 0.0], [np.sin(theta), np.cos(theta), 0.0], [0.0, 0.0, 1.0]]
    )
    err = compute_orientation_error_vector(eye, rot_z)
    assert np.linalg.norm(err) == pytest.approx(theta, abs=1e-6)
    assert np.allclose(err, np.array([0.0, 0.0, theta]), atol=1e-6)


# --- C. Trajectory Generation Tests ---


def test_joint_trajectory_quintic_endpoints_and_limits(sim_runner: SimulationRunner) -> None:
    kin = inspect_robot_kinematics(sim_runner.model)
    q0 = np.array([0.0, 0.0, 0.0, -1.57079, 0.0, 1.57079, -0.7853])
    q1 = np.array([0.3, -0.2, 0.1, -1.9, 0.1, 1.8, -0.4])
    traj = generate_joint_trajectory(q0, q1, kin.arm_joint_limits, duration=1.5)

    assert np.allclose(traj.positions[0], q0)
    assert np.allclose(traj.positions[-1], q1)
    assert np.allclose(traj.velocities[0], np.zeros(7), atol=1e-6)
    assert np.allclose(traj.velocities[-1], np.zeros(7), atol=1e-6)
    assert np.max(np.abs(traj.velocities)) <= 1.2 + 1e-3


def test_cartesian_trajectory_continuity_and_unreachable_rejection(sim_runner: SimulationRunner) -> None:
    state = read_robot_state(sim_runner.model, sim_runner.data)
    solver = DampedLeastSquaresIKSolver(sim_runner.model)

    traj, wp_res = generate_cartesian_trajectory(
        start_position=state.end_effector_position,
        target_position=np.array([0.48, 0.10, 0.48]),
        start_qpos=state.joint_positions,
        ik_solver=solver,
        target_orientation=state.end_effector_orientation,
        duration=1.2,
    )
    assert len(wp_res) >= 7
    assert np.max(np.abs(np.diff(traj.positions, axis=0))) < 0.02

    with pytest.raises(TrajectoryGenerationError):
        generate_cartesian_trajectory(
            start_position=state.end_effector_position,
            target_position=np.array([2.0, 0.0, 0.5]),
            start_qpos=state.joint_positions,
            ik_solver=solver,
        )


def test_validate_trajectory_rejects_discontinuity_and_limit_violation(sim_runner: SimulationRunner) -> None:
    kin = inspect_robot_kinematics(sim_runner.model)
    bad_pos = np.array([[0.0] * 7, [1.5] * 7], dtype=np.float64)
    bad_traj = JointTrajectory(
        timestamps=np.array([0.0, 0.002]),
        positions=bad_pos,
        velocities=np.zeros_like(bad_pos),
        accelerations=np.zeros_like(bad_pos),
        duration=0.002,
        dt=0.002,
    )
    with pytest.raises(TrajectoryGenerationError):
        validate_trajectory(bad_traj, kin.arm_joint_limits, max_joint_velocity=1.2)


# --- D. Controller Tests ---


def test_controller_sets_arm_only_and_preserves_gripper(sim_runner: SimulationRunner) -> None:
    kin = inspect_robot_kinematics(sim_runner.model)
    ctrl = RobotController(sim_runner.model, sim_runner.data, kinematics=kin)
    gripper_before = float(sim_runner.data.ctrl[kin.gripper_actuator_id])

    applied, saturated = ctrl.set_arm_targets(np.array([10.0, 0.0, 0.0, -1.5, 0.0, 1.5, 0.0]), clamp=True)
    assert saturated is True
    assert sim_runner.data.ctrl[kin.gripper_actuator_id] == pytest.approx(gripper_before)
    assert applied.shape == (7,)

    with pytest.raises(ValueError):
        ctrl.set_arm_targets(np.array([10.0, 0.0, 0.0, -1.5, 0.0, 1.5, 0.0]), clamp=False, compensate_gravity=False)


def test_controller_cancellation_and_nan_handling(sim_runner: SimulationRunner) -> None:
    kin = inspect_robot_kinematics(sim_runner.model)
    state = read_robot_state(sim_runner.model, sim_runner.data, kinematics=kin)
    q_end = state.joint_positions + np.array([0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    traj = generate_joint_trajectory(state.joint_positions, q_end, kin.arm_joint_limits, duration=1.0)

    ctrl = RobotController(sim_runner.model, sim_runner.data, kinematics=kin)
    counter = {"n": 0}

    def cancel_after_10() -> bool:
        counter["n"] += 1
        return counter["n"] > 10

    res = ctrl.execute_trajectory(traj, cancel_check=cancel_after_10, settle_steps=0)
    assert res.success is False
    assert res.status == "CANCELLED"
    assert res.steps_executed == 10

    # Validation rejects NaN trajectory before stepping.
    bad_traj = JointTrajectory(
        timestamps=np.array([0.0, 0.002]),
        positions=np.full((2, 7), np.nan),
        velocities=np.zeros((2, 7)),
        accelerations=np.zeros((2, 7)),
        duration=0.002,
        dt=0.002,
    )
    res_nan = ctrl.execute_trajectory(bad_traj)
    assert res_nan.success is False
    assert res_nan.status == "VALIDATION_ERROR"


# --- E. Safety Monitor Tests ---


def test_safety_monitor_contact_classification(sim_runner: SimulationRunner) -> None:
    monitor = SafetyMonitor(sim_runner.model)

    # Normal scene contacts (cubes on table) must be classified ALLOWED.
    check_home = monitor.check_contacts(sim_runner.data)
    assert check_home.safe is True
    assert any(ev.category == "ALLOWED" for ev in check_home.contacts)

    ev_cube = monitor.classify_contact("hand", "cube_red", "hand_c", "cube_red_geom", -0.001)
    assert ev_cube.is_unexpected is True and ev_cube.category == "ROBOT_CUBE"

    ev_table = monitor.classify_contact("link5", "table", "link5_c0", "table_top", 0.0)
    assert ev_table.is_unexpected is True and ev_table.category == "ROBOT_TABLE"

    ev_self = monitor.classify_contact("hand", "link2", "hand_c", "link2_c", 0.0)
    assert ev_self.is_unexpected is True and ev_self.category == "SELF_COLLISION"


def test_safety_monitor_triggers_stop_on_unexpected_collision(sim_runner: SimulationRunner) -> None:
    # Drive arm downward into the tabletop / cubes to verify runtime safety stop.
    service = MotionExecutionService(sim_runner.model, sim_runner.data)
    # Place red cube directly in a descending path or command near table height where fingers touch table/cube.
    sim_runner.env.set_cube_pose("cube_red", (0.5545, 0.0, 0.025))
    # Bypass workspace z-min temporarily on a custom SafetyMonitor with low min_ee_z to test contact stop.
    low_monitor = SafetyMonitor(sim_runner.model, min_ee_z=0.01)
    service_low = MotionExecutionService(sim_runner.model, sim_runner.data, safety_monitor=low_monitor)
    res = service_low.move_to_pose(
        target_position=np.array([0.5545, 0.0, 0.09]),
        duration=1.5,
    )
    assert res.success is False
    assert res.status == "SAFETY_STOP"
    assert res.stop_reason is not None


# --- F. End-to-End Motion Execution Integration Tests ---


def test_execution_service_moves_and_returns_home_accurately(sim_runner: SimulationRunner) -> None:
    service = MotionExecutionService(sim_runner.model, sim_runner.data)
    home_state = read_robot_state(sim_runner.model, sim_runner.data)
    home_pos = home_state.end_effector_position.copy()
    home_rot = home_state.end_effector_orientation.copy()
    gripper_start = home_state.gripper_state.copy()

    target = np.array([0.48, 0.12, 0.48], dtype=np.float64)
    out_res = service.move_to_pose(target, target_orientation=home_rot, duration=1.5)
    assert out_res.success is True
    assert out_res.status == "COMPLETED"
    assert out_res.position_error_m <= 0.005
    assert out_res.orientation_error_rad <= 0.05
    assert out_res.safety_events == []

    ret_res = service.move_to_pose(home_pos, target_orientation=home_rot, duration=1.5)
    assert ret_res.success is True
    assert ret_res.position_error_m <= 0.005
    assert ret_res.orientation_error_rad <= 0.05

    end_state = read_robot_state(sim_runner.model, sim_runner.data)
    assert np.allclose(end_state.gripper_state, gripper_start, atol=1e-3)


def test_execution_service_blocks_failed_ik_before_controller(sim_runner: SimulationRunner) -> None:
    service = MotionExecutionService(sim_runner.model, sim_runner.data)
    q_before = sim_runner.data.qpos.copy()

    res = service.move_to_pose(target_position=np.array([0.95, 0.0, 0.50]))
    assert res.success is False
    assert res.status == "IK_FAILED"
    assert res.controller_result is None
    assert np.allclose(sim_runner.data.qpos, q_before)


def test_execution_service_rejects_invalid_workspace_target(sim_runner: SimulationRunner) -> None:
    service = MotionExecutionService(sim_runner.model, sim_runner.data)
    res = service.move_to_pose(target_position=np.array([0.5, 0.0, -0.2]))
    assert res.success is False
    assert res.status == "INVALID_TARGET"


def test_forward_kinematics_matches_home_pose_and_validates_shape(sim_runner: SimulationRunner) -> None:
    kin = inspect_robot_kinematics(sim_runner.model)
    state = read_robot_state(sim_runner.model, sim_runner.data, kinematics=kin)
    fk_pos, fk_rot, _ = forward_kinematics(sim_runner.model, state.joint_positions, kinematics=kin)
    assert np.allclose(fk_pos, state.end_effector_position, atol=1e-6)
    assert np.allclose(fk_rot, state.end_effector_orientation, atol=1e-6)

    with pytest.raises(ValueError):
        forward_kinematics(sim_runner.model, np.zeros(5), kinematics=kin)


@pytest.mark.parametrize(
    "target_xyz",
    [
        (0.45, 0.15, 0.45),
        (0.50, -0.18, 0.42),
        (0.58, 0.08, 0.55),
        (0.42, 0.00, 0.50),
    ],
)
def test_ik_converges_across_workspace_targets(
    sim_runner: SimulationRunner,
    target_xyz: tuple[float, float, float],
) -> None:
    state = read_robot_state(sim_runner.model, sim_runner.data)
    solver = DampedLeastSquaresIKSolver(sim_runner.model)
    res = solver.solve(
        target_position=np.array(target_xyz, dtype=np.float64),
        initial_qpos=state.joint_positions,
        target_orientation=state.end_effector_orientation,
    )
    assert res.success is True
    assert res.position_error_m <= 0.005
    assert res.orientation_error_rad <= 0.05


def test_ik_fallback_seed_recovers_from_poor_seed(sim_runner: SimulationRunner) -> None:
    state = read_robot_state(sim_runner.model, sim_runner.data)
    solver = DampedLeastSquaresIKSolver(sim_runner.model)
    poor_seed = np.array([2.5, 1.5, -2.5, -0.2, 2.5, 0.1, 2.5], dtype=np.float64)
    res = solver.solve(
        target_position=np.array([0.48, 0.12, 0.48]),
        initial_qpos=poor_seed,
        target_orientation=state.end_effector_orientation,
        fallback_seeds=[state.joint_positions],
    )
    assert res.success is True


def test_joint_trajectory_auto_scales_duration_and_rejects_oob(sim_runner: SimulationRunner) -> None:
    kin = inspect_robot_kinematics(sim_runner.model)
    q0 = np.zeros(7, dtype=np.float64)
    q0[3] = -1.5
    q0[5] = 1.5
    q1 = q0 + np.array([1.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    # Requesting 0.2 s for 1.2 rad move must auto-extend duration to respect max_joint_velocity=1.2 rad/s.
    traj = generate_joint_trajectory(q0, q1, kin.arm_joint_limits, duration=0.2)
    assert traj.duration > 1.5
    assert np.max(np.abs(traj.velocities)) <= 1.2 + 1e-3

    with pytest.raises(TrajectoryGenerationError):
        generate_joint_trajectory(q0, np.array([10.0, 0, 0, -1.5, 0, 1.5, 0]), kin.arm_joint_limits)


def test_controller_rejects_non_finite_targets_and_holds_position(sim_runner: SimulationRunner) -> None:
    ctrl = RobotController(sim_runner.model, sim_runner.data)
    with pytest.raises(ValueError):
        ctrl.set_arm_targets(np.array([np.nan, 0.0, 0.0, -1.5, 0.0, 1.5, 0.0]))

    q_before = np.array([sim_runner.data.qpos[i] for i in ctrl.kinematics.arm_qpos_indices])
    ctrl.hold_current_position()
    for aid, q_val in zip(ctrl.kinematics.arm_actuator_ids, q_before):
        assert np.isfinite(sim_runner.data.ctrl[aid])
        assert abs(sim_runner.data.ctrl[aid] - q_val) < 0.05


def test_safety_monitor_workspace_bounds_and_invalid_target(sim_runner: SimulationRunner) -> None:
    monitor = SafetyMonitor(sim_runner.model)
    assert monitor.validate_target_workspace(np.array([0.5, 0.0, 0.4])).safe is True
    assert monitor.validate_target_workspace(np.array([2.0, 0.0, 0.4])).safe is False
    assert monitor.validate_target_workspace(np.array([0.5, 1.5, 0.4])).safe is False
    assert monitor.validate_target_workspace(np.array([0.5, 0.0, np.nan])).safe is False


def test_execution_service_position_only_mode(sim_runner: SimulationRunner) -> None:
    service = MotionExecutionService(sim_runner.model, sim_runner.data)
    res = service.move_to_pose(
        target_position=np.array([0.50, -0.10, 0.45]),
        preserve_orientation=False,
        duration=1.2,
    )
    assert res.success is True
    assert res.position_error_m <= 0.005
    assert res.orientation_error_rad == 0.0
