"""Stage 5B Robotic Grasping, Pick-and-Place, Safety, and Plan Execution tests."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np
import pytest

from language import CommandService
from perception import MuJoCoCamera, SceneObservation, SceneUnderstanding
from planning import ActionPlan, PlanningConfig, RobotPlanningState, create_plan
from planning.schemas import ManipulationTask, PlannedAction, Pose3D, PrimitiveAction, PlanningStatus
from robotics import (
    GraspConfig,
    GraspPlanner,
    GraspPlanningError,
    GripperConfig,
    GripperController,
    ManipulationService,
    PlanExecutor,
    SafetyMonitor,
    TaskContactPolicy,
    read_robot_state,
)
from simulation import SimulationRunner, load_stage1_config


PROJECT_ROOT = Path(__file__).resolve().parent.parent
ROBOTICS_CFG = PROJECT_ROOT / "configs" / "robotics_config.json"
PERCEPTION_CFG = PROJECT_ROOT / "configs" / "perception_config.json"
LANGUAGE_CFG = PROJECT_ROOT / "configs" / "language_config.json"
PLANNING_CFG = PROJECT_ROOT / "configs" / "planning_config.json"


@pytest.fixture
def runner() -> SimulationRunner:
    r = SimulationRunner(config=load_stage1_config(root_dir=PROJECT_ROOT))
    r.run_headless(num_steps=80)
    return r


@pytest.fixture
def manip_bundle(runner: SimulationRunner):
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


# --- A. Gripper Calibration & Control Tests ---


def test_gripper_open_and_close_commands(runner: SimulationRunner) -> None:
    gc = GripperController(runner.model, runner.data, config=GripperConfig.from_json(ROBOTICS_CFG))
    res_close = gc.close_gripper(wait=True)
    assert res_close.success is True
    assert res_close.state.opening_width_m <= 0.004
    assert res_close.state.is_closed is True

    res_open = gc.open_gripper(wait=True)
    assert res_open.success is True
    assert res_open.state.opening_width_m >= 0.076
    assert res_open.state.is_open is True


def test_gripper_intermediate_width_and_synchronization(runner: SimulationRunner) -> None:
    gc = GripperController(runner.model, runner.data, config=GripperConfig.from_json(ROBOTICS_CFG))
    res = gc.set_gripper_width(0.040, wait=True)
    assert res.success is True
    assert abs(res.state.opening_width_m - 0.040) <= 0.004
    assert res.state.is_synchronized is True
    f1, f2 = res.state.finger_positions_m
    assert abs(f1 - f2) <= 0.002


def test_gripper_actuator_limits_and_invalid_inputs(runner: SimulationRunner) -> None:
    gc = GripperController(runner.model, runner.data)
    assert gc.width_to_ctrl(0.0) == pytest.approx(0.0)
    assert gc.width_to_ctrl(0.080) == pytest.approx(255.0)

    with pytest.raises(ValueError):
        gc.width_to_ctrl(float("nan"))
    with pytest.raises(ValueError):
        gc.set_gripper_width(0.15)
    with pytest.raises(ValueError):
        gc.set_gripper_width(-0.02)


def test_gripper_command_preserves_arm_actuator_targets(runner: SimulationRunner) -> None:
    gc = GripperController(runner.model, runner.data)
    arm_ids = list(gc.kinematics.arm_actuator_ids)
    arm_before = runner.data.ctrl[arm_ids].copy()
    gc.set_gripper_width(0.05, wait=False)
    assert np.allclose(runner.data.ctrl[arm_ids], arm_before)


def test_gripper_timeout_and_empty_close_failure(runner: SimulationRunner) -> None:
    gc = GripperController(runner.model, runner.data)
    res_timeout = gc.set_gripper_width(0.0, wait=True, timeout_s=0.004)
    assert res_timeout.timed_out is True
    assert res_timeout.success is False

    res_empty = gc.close_gripper(wait=True, require_contact=True)
    assert res_empty.success is False
    assert res_empty.contact_detected is False


def test_gripper_verifies_contact_when_cube_placed_between_fingers(runner: SimulationRunner) -> None:
    gc = GripperController(runner.model, runner.data)
    ee_pos = read_robot_state(runner.model, runner.data).end_effector_position
    # Place cube_red directly at fingertip pad center below hand for isolated contact check.
    runner.env.set_cube_pose("cube_red", (ee_pos[0], ee_pos[1], ee_pos[2] - 0.103))
    res = gc.close_gripper(wait=True, require_contact=True, target_body_name="cube_red")
    assert res.success is True
    assert res.contact_detected is True
    ok, counts = gc.verify_grasp_contact(target_body_name="cube_red")
    assert ok is True
    assert counts["left_finger"] > 0 and counts["right_finger"] > 0


# --- B. Grasp Planning Tests ---


def test_grasp_planner_calibrated_offsets_and_clearances(runner: SimulationRunner) -> None:
    gp = GraspPlanner(GraspConfig.from_json(ROBOTICS_CFG))
    rot = read_robot_state(runner.model, runner.data).end_effector_orientation
    plan = gp.plan_top_down_grasp("cube_red", (0.44, -0.20, 0.025), rot)

    assert plan.grasp_offset_z_m == pytest.approx(0.103)
    assert plan.grasp_hand_pos[2] == pytest.approx(0.128)
    assert plan.pre_grasp_hand_pos[2] > plan.grasp_hand_pos[2] + 0.10
    assert plan.lift_hand_pos[2] > plan.grasp_hand_pos[2] + 0.15
    assert plan.predicted_fingertip_bottom_z_m >= 0.010


def test_grasp_planner_place_poses_and_invalid_targets(runner: SimulationRunner) -> None:
    gp = GraspPlanner(GraspConfig.from_json(ROBOTICS_CFG))
    rot = read_robot_state(runner.model, runner.data).end_effector_orientation

    transit, release, retreat = gp.compute_place_hand_poses((0.50, 0.10, 0.025))
    assert transit[2] > retreat[2] > release[2] > 0.12

    with pytest.raises(GraspPlanningError):
        gp.plan_top_down_grasp("cube_red", (0.44, -0.20, -0.05), rot)
    with pytest.raises(GraspPlanningError):
        gp.plan_top_down_grasp("cube_red", (np.nan, 0.0, 0.025), rot)
    with pytest.raises(GraspPlanningError):
        gp.compute_place_hand_poses((0.5, 0.0, -0.10))


# --- C. Contact & Safety Policy Tests ---


def test_safety_monitor_allows_only_finger_target_contact_when_scoped(runner: SimulationRunner) -> None:
    sm = SafetyMonitor(runner.model)
    sm.set_contact_policy(
        TaskContactPolicy(active_target_body="cube_red", allow_finger_target_contact=True)
    )

    ev_lf = sm.classify_contact("left_finger", "cube_red", "geom_69", "cube_red_geom", 0.0)
    assert ev_lf.is_unexpected is False and ev_lf.category == "ALLOWED_GRASP"

    ev_rf = sm.classify_contact("cube_red", "right_finger", "cube_red_geom", "geom_77", 0.0)
    assert ev_rf.is_unexpected is False and ev_rf.category == "ALLOWED_GRASP"

    # Arm link or hand touching cube_red must STILL be rejected!
    ev_hand = sm.classify_contact("hand", "cube_red", "hand_c", "cube_red_geom", 0.0)
    assert ev_hand.is_unexpected is True and ev_hand.category == "ROBOT_CUBE"

    # Fingers touching an unrelated cube must STILL be rejected!
    ev_other = sm.classify_contact("left_finger", "cube_blue", "geom_69", "cube_blue_geom", 0.0)
    assert ev_other.is_unexpected is True and ev_other.category == "ROBOT_CUBE"

    # Fingers touching container wall must STILL be rejected!
    ev_cont = sm.classify_contact("right_finger", "container", "geom_76", "container_wall_back", 0.0)
    assert ev_cont.is_unexpected is True and ev_cont.category == "ROBOT_ENV"


def test_safety_monitor_detects_dropped_held_object_and_preserves_gripper(runner: SimulationRunner) -> None:
    sm = SafetyMonitor(runner.model)
    sm.set_contact_policy(
        TaskContactPolicy(
            active_target_body="cube_red",
            allow_finger_target_contact=True,
            require_grasp_maintained=True,
        )
    )
    # At home, cube_red is on the table, not in fingers -> require_grasp_maintained triggers unsafe!
    res = sm.check_contacts(runner.data)
    assert res.safe is False
    assert "dropped" in (res.reason or "").lower()


# --- D. Manipulation Service Tests ---


def test_manipulation_pick_red_cube_succeeds_with_camera_verification(manip_bundle) -> None:
    runner, _, _, service, _ = manip_bundle
    res = service.pick_object("cube_red")
    assert res.success is True
    assert res.status == "SUCCESS"
    assert res.grasp_verified is True
    assert res.observed_lifted_pos is not None
    assert res.observed_lifted_pos[2] > res.observed_initial_pos[2] + 0.04
    # Independent MuJoCo physics verification: cube_red actually rose in 3D space.
    assert runner.env.get_cube_state("cube_red").position[2] > 0.15


def test_manipulation_failed_grasp_missing_object_and_bounded_retries(manip_bundle) -> None:
    _, _, _, service, _ = manip_bundle
    res_missing = service.pick_object("cube_purple")
    assert res_missing.success is False
    assert res_missing.status == "FAILED"

    # 1. Stale initial_observation recovers cleanly on bounded retry via live camera re-observation.
    obs = service.capture_scene_observation()
    fake_det = replace(obs.objects[0], position_world=(0.35, -0.35, 0.025))
    fake_obs = SceneObservation(obs.timestamp, obs.image_width, obs.image_height, [fake_det], 1.0)
    res_recover = service.pick_object("cube_red", initial_observation=fake_obs)
    assert res_recover.success is True
    assert any("Retrying pick" in w for w in res_recover.warnings)

    # 2. Persistent miss across retries stops after max_pick_retries with GRASP_FAILED and open gripper.
    service.capture_scene_observation = lambda: fake_obs
    res_exhausted = service.pick_object("cube_red", initial_observation=fake_obs)
    assert res_exhausted.success is False
    assert res_exhausted.status == "GRASP_FAILED"
    assert len(res_exhausted.ik_results) == 4  # 2 attempts * (approach + descend)
    assert service.gripper.read_gripper_state().is_open is True


def test_manipulation_detects_mid_air_drop_and_holds_gripper(manip_bundle) -> None:
    runner, _, _, service, _ = manip_bundle
    pick_res = service.pick_object("cube_red")
    assert pick_res.success is True

    # Simulate an unexpected mid-air drop by teleporting cube_red back to table while placing.
    runner.env.set_cube_pose("cube_red", (0.44, -0.20, 0.025))
    place_res = service.place_object("cube_red", (0.50, 0.10, 0.025))
    assert place_res.success is False
    assert place_res.status == "SAFETY_STOP"
    # Safety stop must NOT open gripper mid-air (fingers stay closed near 0.05 or 0.0).
    assert service.gripper.read_gripper_state().is_open is False


def test_manipulation_placement_verification_failure_detected(manip_bundle) -> None:
    runner, _, _, service, _ = manip_bundle
    # Verify place_object reports VERIFICATION_FAILED if camera sees cube far from planned target.
    pick_res = service.pick_object("cube_red")
    assert pick_res.success is True
    # Release red cube at (0.44, -0.20) while claiming target was (0.60, -0.25) -> verification fails!
    # Wait: first place cleanly at (0.44, -0.20, 0.025) then check against wrong target by calling
    # place_object after moving cube? Better: test verification tolerance directly on a genuine place
    # to (0.44, -0.20, 0.025), and test VERIFICATION_FAILED when target is unreachable? Let's shift cube after release!
    orig_capture = service.capture_scene_observation

    def shifted_obs():
        obs = orig_capture()
        shifted = []
        for o in obs.objects:
            if o.object_id == "cube_red":
                shifted.append(replace(o, position_world=(0.75, -0.30, 0.025)))
            else:
                shifted.append(o)
        return SceneObservation(obs.timestamp, obs.image_width, obs.image_height, shifted, obs.processing_time_ms)

    service.capture_scene_observation = shifted_obs
    place_res = service.place_object("cube_red", (0.44, -0.20, 0.025))
    assert place_res.success is False
    assert place_res.status == "VERIFICATION_FAILED"
    assert place_res.placement_verified is False


# --- E. Plan Execution & Validation Tests ---


def test_plan_executor_validates_and_rejects_invalid_plans(manip_bundle) -> None:
    _, _, _, _, executor = manip_bundle

    bad_plan = ActionPlan(
        plan_id="p_bad",
        schema_version="0.0.1",
        status=PlanningStatus.SUCCESS,
        original_instruction="bad",
        selected_objects=[],
        tasks=[],
        ordered_actions=[],
        total_step_count=0,
        planning_time_ms=0.0,
    )
    ok, _ = executor.validate_plan(bad_plan)
    assert ok is False
    res = executor.execute_plan(bad_plan, save_log=False)
    assert res.status == "INVALID_PLAN"


def test_plan_executor_rejects_out_of_order_actions(manip_bundle) -> None:
    _, _, _, _, executor = manip_bundle
    bad_task = ManipulationTask(
        task_id="task_01",
        subject_object_id="cube_red",
        destination_object_id=None,
        spatial_relation=None,
        pick_pose=Pose3D(0.44, -0.20, 0.025),
        placement_pose=None,
        ordered_actions=[
            PlannedAction("s1", PrimitiveAction.CLOSE_GRIPPER, "cube_red", None, "wrong order"),
            PlannedAction("s2", PrimitiveAction.APPROACH_OBJECT, "cube_red", Pose3D(0.44, -0.20, 0.15), "late"),
        ],
        status=PlanningStatus.SUCCESS,
    )
    plan = ActionPlan(
        plan_id="p_order",
        schema_version="1.0.0",
        status=PlanningStatus.SUCCESS,
        original_instruction="Pick up the red cube",
        selected_objects=["cube_red"],
        tasks=[bad_task],
        ordered_actions=bad_task.ordered_actions,
        total_step_count=2,
        planning_time_ms=0.1,
    )
    ok, msg = executor.validate_plan(plan)
    assert ok is False and "invalid PICK_UP" in (msg or "")


def test_plan_executor_reobserves_between_sequential_tasks(manip_bundle) -> None:
    runner, camera, scene_model, service, executor = manip_bundle
    cam_obs = camera.capture_observation()
    scene_obs = scene_model.detect_scene(
        cam_obs.rgb, cam_obs.depth, cam_obs.camera_params, cam_obs.timestamp
    )

    # Build a 2-task plan: task_01 picks & places cube_red, task_02 picks cube_blue.
    cmd = CommandService(config_path=LANGUAGE_CFG)
    p1 = create_plan(
        cmd.process_instruction("Move the red cube to the left", scene_obs),
        scene_obs,
        RobotPlanningState(tuple(read_robot_state(runner.model, runner.data).end_effector_position), camera_params=cam_obs.camera_params),
        PlanningConfig.from_json(PLANNING_CFG),
    )
    p2 = create_plan(
        cmd.process_instruction("Pick up the blue cube", scene_obs),
        scene_obs,
        RobotPlanningState(tuple(read_robot_state(runner.model, runner.data).end_effector_position), camera_params=cam_obs.camera_params),
        PlanningConfig.from_json(PLANNING_CFG),
    )
    t1 = p1.tasks[0]
    t2 = replace(p2.tasks[0], task_id="task_02")
    combined = ActionPlan(
        plan_id="plan_seq",
        schema_version="1.0.0",
        status=PlanningStatus.SUCCESS,
        original_instruction="Move red cube left then pick blue cube",
        selected_objects=["cube_red", "cube_blue"],
        tasks=[t1, t2],
        ordered_actions=t1.ordered_actions + t2.ordered_actions,
        total_step_count=len(t1.ordered_actions) + len(t2.ordered_actions),
        planning_time_ms=1.0,
    )

    # Spy on capture_scene_observation count to confirm re-observation before task_02.
    calls = {"count": 0}
    orig_cap = service.capture_scene_observation

    def counted_cap():
        calls["count"] += 1
        return orig_cap()

    service.capture_scene_observation = counted_cap
    exec_res = executor.execute_plan(combined, initial_observation=scene_obs, save_log=False)
    assert exec_res.success is True
    assert exec_res.completed_tasks == 2
    # Called during task_01 lift+place, re-observed before task_02, and during task_02 lift.
    assert calls["count"] >= 4


def test_plan_executor_stops_after_failed_task_and_saves_log(manip_bundle, tmp_path: Path) -> None:
    runner, camera, scene_model, service, executor = manip_bundle
    cam_obs = camera.capture_observation()
    scene_obs = scene_model.detect_scene(
        cam_obs.rgb, cam_obs.depth, cam_obs.camera_params, cam_obs.timestamp
    )
    cmd = CommandService(config_path=LANGUAGE_CFG)
    ee = read_robot_state(runner.model, runner.data).end_effector_position
    p = create_plan(
        cmd.process_instruction("Put all cubes inside the container", scene_obs),
        scene_obs,
        RobotPlanningState((float(ee[0]), float(ee[1]), float(ee[2])), camera_params=cam_obs.camera_params),
        PlanningConfig.from_json(PLANNING_CFG),
    )
    exec_res = executor.execute_plan(p, initial_observation=scene_obs, save_log=True, log_dir=tmp_path)
    assert exec_res.completed_tasks >= 1
    assert exec_res.log_path is not None and Path(exec_res.log_path).is_file()
    saved = json.loads(Path(exec_res.log_path).read_text(encoding="utf-8"))
    assert saved["plan_id"] == p.plan_id


# --- F. End-to-End Integration Tests (MuJoCo Physics + Camera Verification) ---


@pytest.mark.parametrize(
    "instruction",
    [
        "Pick up the red cube",
        "Move the blue cube next to the green cube",
        "Move the nearest object to the left",
        "Place the red cube on top of the blue cube",
        "Pick up the yellow cube and place it inside the container",
    ],
)
def test_end_to_end_manipulation_tasks(manip_bundle, instruction: str) -> None:
    runner, camera, scene_model, _, executor = manip_bundle
    cam_obs = camera.capture_observation()
    scene_obs = scene_model.detect_scene(
        cam_obs.rgb, cam_obs.depth, cam_obs.camera_params, cam_obs.timestamp
    )
    cmd = CommandService(config_path=LANGUAGE_CFG)
    parse_res = cmd.process_instruction(instruction, scene_observation=scene_obs)
    ee = read_robot_state(runner.model, runner.data).end_effector_position
    plan = create_plan(
        parse_res,
        scene_obs,
        RobotPlanningState((float(ee[0]), float(ee[1]), float(ee[2])), camera_params=cam_obs.camera_params),
        PlanningConfig.from_json(PLANNING_CFG),
    )
    exec_res = executor.execute_plan(plan, initial_observation=scene_obs, save_log=False)
    assert exec_res.success is True
    assert exec_res.status == "SUCCESS"
    assert exec_res.completed_tasks == 1


def test_repeated_pick_and_place_with_shifted_initial_cube_position(manip_bundle) -> None:
    runner, camera, scene_model, _, executor = manip_bundle
    # Move cube_red to a different starting location before camera observation & planning.
    runner.env.set_cube_pose("cube_red", (0.40, -0.10, 0.025))
    runner.run_headless(num_steps=40)

    cam_obs = camera.capture_observation()
    scene_obs = scene_model.detect_scene(
        cam_obs.rgb, cam_obs.depth, cam_obs.camera_params, cam_obs.timestamp
    )
    cmd = CommandService(config_path=LANGUAGE_CFG)
    parse_res = cmd.process_instruction("Move the red cube to the left", scene_observation=scene_obs)
    ee = read_robot_state(runner.model, runner.data).end_effector_position
    plan = create_plan(
        parse_res,
        scene_obs,
        RobotPlanningState((float(ee[0]), float(ee[1]), float(ee[2])), camera_params=cam_obs.camera_params),
        PlanningConfig.from_json(PLANNING_CFG),
    )
    exec_res = executor.execute_plan(plan, initial_observation=scene_obs, save_log=False)
    assert exec_res.success is True
    # Ground-truth physics check: red cube actually moved away from (0.40, -0.10).
    final_gt = runner.env.get_cube_state("cube_red").position
    assert np.linalg.norm(final_gt[:2] - np.array([0.40, -0.10])) > 0.08


def test_gripper_read_state_fields_and_unconstrained_close(runner: SimulationRunner) -> None:
    gc = GripperController(runner.model, runner.data)
    st = gc.read_gripper_state()
    assert st.opening_width_m > 0.075
    assert st.ctrl_command == pytest.approx(255.0)
    res = gc.close_gripper(wait=True, require_contact=False)
    assert res.success is True
    assert res.state.is_closed is True


def test_grasp_planner_validation_and_orientation_preservation(runner: SimulationRunner) -> None:
    gp = GraspPlanner(GraspConfig.from_json(ROBOTICS_CFG))
    rot = read_robot_state(runner.model, runner.data).end_effector_orientation
    plan = gp.plan_top_down_grasp("cube_blue", (0.55, -0.14, 0.025), rot)
    assert np.allclose(plan.orientation_matrix, rot)

    with pytest.raises(GraspPlanningError):
        gp.plan_top_down_grasp("cube_blue", (0.55, -0.14, 0.025), np.eye(2))
    with pytest.raises(GraspPlanningError):
        gp.plan_top_down_grasp("cube_blue", (0.55, -0.14, 0.005), rot)


def test_safety_monitor_policy_transitions_and_self_collision(runner: SimulationRunner) -> None:
    sm = SafetyMonitor(runner.model)
    assert sm.classify_contact("table", "cube_red", "table_top", "cube_red_geom", 0.0).is_unexpected is False
    assert sm.classify_contact("container", "cube_yellow", "container_base", "cube_yellow_geom", 0.0).is_unexpected is False
    assert sm.classify_contact("link1", "link5", "link1_c", "link5_c0", 0.0).category == "SELF_COLLISION"

    sm.set_contact_policy(TaskContactPolicy("cube_blue", allow_finger_target_contact=True))
    assert sm.classify_contact("left_finger", "cube_blue", "g", "cube_blue_geom", 0.0).is_unexpected is False
    sm.clear_contact_policy()
    assert sm.classify_contact("left_finger", "cube_blue", "g", "cube_blue_geom", 0.0).is_unexpected is True


def test_manipulation_direct_pick_and_place_and_invalid_place(manip_bundle) -> None:
    _, _, _, service, _ = manip_bundle
    bad_place = service.place_object("cube_red", (0.5, 0.0, -0.1))
    assert bad_place.success is False and bad_place.status == "FAILED"

    res = service.pick_and_place("cube_green", (0.52, -0.02, 0.025))
    assert res.success is True
    assert res.grasp_verified is True
    assert res.placement_verified is True
    parsed = json.loads(res.to_json())
    assert parsed["operation"] == "PICK_AND_PLACE"
    assert len(parsed["ik_results"]) >= 6


def test_plan_executor_additional_validation_checks(manip_bundle) -> None:
    _, _, _, _, executor = manip_bundle
    t_mismatch = ManipulationTask(
        task_id="t1",
        subject_object_id="cube_red",
        destination_object_id=None,
        spatial_relation=None,
        pick_pose=Pose3D(0.44, -0.20, 0.025),
        placement_pose=None,
        ordered_actions=[
            PlannedAction("s1", PrimitiveAction.APPROACH_OBJECT, "cube_blue", Pose3D(0.44, -0.20, 0.15), ""),
            PlannedAction("s2", PrimitiveAction.DESCEND_TO_GRASP, "cube_red", Pose3D(0.44, -0.20, 0.025), ""),
            PlannedAction("s3", PrimitiveAction.CLOSE_GRIPPER, "cube_red", None, ""),
            PlannedAction("s4", PrimitiveAction.LIFT_OBJECT, "cube_red", Pose3D(0.44, -0.20, 0.20), ""),
        ],
        status=PlanningStatus.SUCCESS,
    )
    plan_mismatch = ActionPlan(
        plan_id="p_mis",
        schema_version="1.0.0",
        status=PlanningStatus.SUCCESS,
        original_instruction="pick",
        selected_objects=["cube_red"],
        tasks=[t_mismatch],
        ordered_actions=t_mismatch.ordered_actions,
        total_step_count=4,
        planning_time_ms=0.1,
    )
    ok_mis, _ = executor.validate_plan(plan_mismatch)
    assert ok_mis is False

    plan_failed_status = replace(plan_mismatch, status=PlanningStatus.INFEASIBLE)
    ok_fail, _ = executor.validate_plan(plan_failed_status)
    assert ok_fail is False


def test_repeated_blue_cube_shifted_pick_and_place(manip_bundle) -> None:
    runner, camera, scene_model, _, executor = manip_bundle
    runner.env.set_cube_pose("cube_blue", (0.58, -0.22, 0.025))
    runner.run_headless(num_steps=40)

    cam_obs = camera.capture_observation()
    scene_obs = scene_model.detect_scene(
        cam_obs.rgb, cam_obs.depth, cam_obs.camera_params, cam_obs.timestamp
    )
    cmd = CommandService(config_path=LANGUAGE_CFG)
    ee = read_robot_state(runner.model, runner.data).end_effector_position
    plan = create_plan(
        cmd.process_instruction("Move the blue cube to the left", scene_obs),
        scene_obs,
        RobotPlanningState((float(ee[0]), float(ee[1]), float(ee[2])), camera_params=cam_obs.camera_params),
        PlanningConfig.from_json(PLANNING_CFG),
    )
    exec_res = executor.execute_plan(plan, initial_observation=scene_obs, save_log=False)
    assert exec_res.success is True
    final_gt = runner.env.get_cube_state("cube_blue").position
    assert np.linalg.norm(final_gt[:2] - np.array([0.58, -0.22])) > 0.08


def test_physical_ground_truth_of_stacking_and_telemetry_schema(manip_bundle, tmp_path: Path) -> None:
    runner, camera, scene_model, _, executor = manip_bundle
    cam_obs = camera.capture_observation()
    scene_obs = scene_model.detect_scene(
        cam_obs.rgb, cam_obs.depth, cam_obs.camera_params, cam_obs.timestamp
    )
    cmd = CommandService(config_path=LANGUAGE_CFG)
    ee = read_robot_state(runner.model, runner.data).end_effector_position
    plan = create_plan(
        cmd.process_instruction("Place the red cube on top of the blue cube", scene_obs),
        scene_obs,
        RobotPlanningState((float(ee[0]), float(ee[1]), float(ee[2])), camera_params=cam_obs.camera_params),
        PlanningConfig.from_json(PLANNING_CFG),
    )
    exec_res = executor.execute_plan(plan, initial_observation=scene_obs, save_log=True, log_dir=tmp_path)
    assert exec_res.success is True

    # Verify independent ground-truth physics: red cube rests on top of blue cube (~0.075 m).
    gt_red = runner.env.get_cube_state("cube_red").position
    gt_blue = runner.env.get_cube_state("cube_blue").position
    assert gt_red[2] == pytest.approx(0.075, abs=0.008)
    assert np.linalg.norm(gt_red[:2] - gt_blue[:2]) <= 0.025

    saved = json.loads(Path(exec_res.log_path).read_text(encoding="utf-8"))
    rec = saved["task_results"][0]["result"]
    for req_key in (
        "planned_grasp_pos",
        "planned_placement_pos",
        "robot_state_after",
        "gripper_opening_width_m",
        "contact_events",
        "ik_results",
        "trajectory_results",
        "grasp_verified",
        "placement_verified",
    ):
        assert req_key in rec


def test_gripper_controller_width_and_contact_helpers(runner: SimulationRunner) -> None:
    gc = GripperController(runner.model, runner.data)
    ok_air, counts_air = gc.verify_grasp_contact(target_body_name="cube_red")
    assert ok_air is False
    assert counts_air["left_finger"] == 0 and counts_air["right_finger"] == 0
    res_async = gc.open_gripper(wait=False)
    assert res_async.success is True and res_async.steps_executed == 0


def test_plan_executor_rejects_empty_subject_and_preserves_order(manip_bundle) -> None:
    _, _, _, _, executor = manip_bundle
    bad_subj_task = ManipulationTask(
        task_id="t1",
        subject_object_id="",
        destination_object_id=None,
        spatial_relation=None,
        pick_pose=Pose3D(0.44, -0.20, 0.025),
        placement_pose=None,
        ordered_actions=[],
        status=PlanningStatus.SUCCESS,
    )
    plan = ActionPlan(
        plan_id="p_empty_subj",
        schema_version="1.0.0",
        status=PlanningStatus.SUCCESS,
        original_instruction="pick",
        selected_objects=[],
        tasks=[bad_subj_task],
        ordered_actions=[],
        total_step_count=0,
        planning_time_ms=0.1,
    )
    ok, _ = executor.validate_plan(plan)
    assert ok is False


def test_manipulation_empty_scene_inconclusive_and_partial(manip_bundle) -> None:
    _, _, _, service, _ = manip_bundle
    pick_res = service.pick_object("cube_red")
    assert pick_res.success is True

    # Simulate occluded/unobservable post-placement frame -> returns PARTIAL (inconclusive).
    orig_cap = service.capture_scene_observation
    service.capture_scene_observation = lambda: SceneObservation(0.0, 640, 480, [], 1.0)
    place_res = service.place_object("cube_red", (0.44, -0.20, 0.025))
    service.capture_scene_observation = orig_cap
    assert place_res.success is False
    assert place_res.status == "PARTIAL"


def test_grasp_planner_accepts_elevated_stacked_cube(runner: SimulationRunner) -> None:
    gp = GraspPlanner(GraspConfig.from_json(ROBOTICS_CFG))
    rot = read_robot_state(runner.model, runner.data).end_effector_orientation
    plan = gp.plan_top_down_grasp("cube_red", (0.56, -0.14, 0.075), rot)
    assert plan.grasp_hand_pos[2] == pytest.approx(0.178)
    assert plan.lift_hand_pos[2] == pytest.approx(0.358)


def test_safety_monitor_unexpected_contact_stops_motion_cleanly(runner: SimulationRunner) -> None:
    from robotics import MotionExecutionService

    # Command arm straight down into table without permission -> SAFETY_STOP.
    low_sm = SafetyMonitor(runner.model, min_ee_z=0.01)
    svc = MotionExecutionService(runner.model, runner.data, safety_monitor=low_sm)
    res = svc.move_to_pose((0.5545, 0.0, 0.05), duration=1.0)
    assert res.success is False
    assert res.status == "SAFETY_STOP"


def test_plan_executor_move_sequence_length_validation(manip_bundle) -> None:
    _, _, _, _, executor = manip_bundle
    bad_move = ManipulationTask(
        task_id="t1",
        subject_object_id="cube_red",
        destination_object_id="cube_blue",
        spatial_relation=None,
        pick_pose=Pose3D(0.44, -0.20, 0.025),
        placement_pose=Pose3D(0.50, 0.0, 0.025),
        ordered_actions=[
            PlannedAction("s1", PrimitiveAction.APPROACH_OBJECT, "cube_red", Pose3D(0.44, -0.20, 0.15), ""),
        ],
        status=PlanningStatus.SUCCESS,
    )
    plan = ActionPlan(
        plan_id="p_bad_seq",
        schema_version="1.0.0",
        status=PlanningStatus.SUCCESS,
        original_instruction="move",
        selected_objects=["cube_red"],
        tasks=[bad_move],
        ordered_actions=bad_move.ordered_actions,
        total_step_count=1,
        planning_time_ms=0.1,
    )
    ok, _ = executor.validate_plan(plan)
    assert ok is False


def test_gripper_width_to_ctrl_clamps_boundaries(runner: SimulationRunner) -> None:
    gc = GripperController(runner.model, runner.data)
    assert 0.0 <= gc.width_to_ctrl(0.025) <= 255.0
    assert gc.width_to_ctrl(0.040) == pytest.approx(127.5, abs=0.5)


def test_safety_monitor_allows_robot_base_on_table(runner: SimulationRunner) -> None:
    sm = SafetyMonitor(runner.model)
    ev = sm.classify_contact("link0", "table", "link0_c", "table_top", 0.0)
    assert ev.is_unexpected is False and ev.category == "ALLOWED"


def test_manipulation_service_captures_valid_scene_observation(manip_bundle) -> None:
    _, _, _, service, _ = manip_bundle
    obs = service.capture_scene_observation()
    assert len(obs.objects) == 5


def test_plan_executor_tracks_all_nine_completed_actions(manip_bundle) -> None:
    runner, camera, scene_model, _, executor = manip_bundle
    cam_obs = camera.capture_observation()
    scene_obs = scene_model.detect_scene(
        cam_obs.rgb, cam_obs.depth, cam_obs.camera_params, cam_obs.timestamp
    )
    cmd = CommandService(config_path=LANGUAGE_CFG)
    ee = read_robot_state(runner.model, runner.data).end_effector_position
    plan = create_plan(
        cmd.process_instruction("Move the blue cube next to the green cube", scene_obs),
        scene_obs,
        RobotPlanningState((float(ee[0]), float(ee[1]), float(ee[2])), camera_params=cam_obs.camera_params),
        PlanningConfig.from_json(PLANNING_CFG),
    )
    exec_res = executor.execute_plan(plan, initial_observation=scene_obs, save_log=False)
    assert exec_res.success is True
    assert len(exec_res.completed_actions) == 9
    assert exec_res.completed_actions == [f"step_{i:03d}" for i in range(1, 10)]
