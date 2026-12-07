"""Stage 7 tests for candidate generation, world-model risk scoring, closed-loop execution, and recovery."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from configs import PathConfig
from language import CommandService
from perception import CameraParameters, MuJoCoCamera, ObjectDetection, SceneObservation, SceneUnderstanding
from planning import (
    ActionPlan,
    CandidateGenerationConfig,
    CandidateGenerator,
    PlanningConfig,
    PlanningStatus,
    PrimitiveAction,
    RiskAwareScorer,
    RiskScoringConfig,
    RobotPlanningState,
)
from planning.model_based_planner import ModelBasedPlanResult, ModelBasedPlanner, create_model_based_plan
from robotics import (
    ClosedLoopExecutor,
    ManipulationService,
    RecoveryAction,
    RecoveryManager,
    RecoveryScenario,
    RobotState,
    read_robot_state,
)
from robotics.decision_execution_service import DecisionExecutionService
from simulation import SimulationRunner, load_stage1_config
from world_model import (
    BaselineAwarePredictionPolicy,
    CandidateEvaluation,
    CandidateWorldModelEvaluator,
    CheckpointVerificationError,
    PredictedWorldState,
    PredictionMethod,
    PredictionMonitor,
    PredictionMonitorConfig,
    PredictionPolicyConfig,
    RuntimeObservationEncoder,
    WorldModelPredictor,
    WorldObjectState,
    WorldState,
    save_stage7_decision_visualization,
    verify_world_model_checkpoints,
)
from world_model.stage7_evaluation import PairedTrialSpec, run_paired_evaluation

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PLANNING_CFG = PROJECT_ROOT / "configs" / "planning_config.json"
LANGUAGE_CFG = PROJECT_ROOT / "configs" / "language_config.json"
PERCEPTION_CFG = PROJECT_ROOT / "configs" / "perception_config.json"
ROBOTICS_CFG = PROJECT_ROOT / "configs" / "robotics_config.json"
STAGE7_CFG = PROJECT_ROOT / "configs" / "stage7_config.json"
CKPT_DIR = PROJECT_ROOT / "artifacts" / "stage6" / "checkpoints"


def _sample_scene(
    red_xy: tuple[float, float] = (0.44, -0.20),
    blue_xy: tuple[float, float] = (0.56, -0.14),
    green_xy: tuple[float, float] = (0.44, 0.04),
    yellow_xy: tuple[float, float] = (0.58, 0.02),
    include_red: bool = True,
) -> SceneObservation:
    objs: list[ObjectDetection] = [
        ObjectDetection("cube_blue", "cube", "BLUE", (120, 120, 22, 22), (131.0, 131.0), (*blue_xy, 0.025), 400, 0.9),
        ObjectDetection("cube_green", "cube", "GREEN", (150, 120, 22, 22), (161.0, 131.0), (*green_xy, 0.025), 400, 0.9),
        ObjectDetection("cube_yellow", "cube", "YELLOW", (180, 120, 22, 22), (191.0, 131.0), (*yellow_xy, 0.025), 400, 0.9),
        ObjectDetection("container", "container", "PURPLE", (300, 220, 80, 60), (340.0, 250.0), (0.48, 0.28, 0.0375), 3000, 0.85),
    ]
    if include_red:
        objs.insert(
            0,
            ObjectDetection("cube_red", "cube", "RED", (90, 120, 22, 22), (101.0, 131.0), (*red_xy, 0.025), 400, 0.9),
        )
    return SceneObservation(timestamp=1.0, image_width=640, image_height=480, objects=objs, processing_time_ms=5.0)


def _sample_robot_state(ee_pos: tuple[float, float, float] = (0.5545, 0.0, 0.6245)) -> RobotState:
    rot = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
    return RobotState(
        joint_positions=np.array([0.0, 0.0, 0.0, -1.57079, 0.0, 1.57079, -0.7853], dtype=np.float64),
        joint_velocities=np.zeros(7, dtype=np.float64),
        end_effector_position=np.array(ee_pos, dtype=np.float64),
        end_effector_orientation=rot,
        end_effector_quaternion=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
        end_effector_velocity=np.zeros(6, dtype=np.float64),
        gripper_state=np.array([0.04, 0.04], dtype=np.float64),
        simulation_time=1.0,
    )


@pytest.fixture
def sim_runner() -> SimulationRunner:
    r = SimulationRunner(config=load_stage1_config(root_dir=PROJECT_ROOT))
    r.run_headless(num_steps=80)
    return r


@pytest.fixture
def mujoco_bundle(sim_runner: SimulationRunner):
    cam = MuJoCoCamera(sim_runner.model, sim_runner.data, camera_name="overview", width=640, height=480)
    sm = SceneUnderstanding(config_path=PERCEPTION_CFG)
    manip = ManipulationService(
        sim_runner.model,
        sim_runner.data,
        camera=cam,
        scene_understanding=sm,
        config_path=ROBOTICS_CFG,
    )
    svc = DecisionExecutionService(manip, stage7_config_path=STAGE7_CFG)
    yield sim_runner, cam, sm, manip, svc
    manip.close()
    cam.close()


# --- A. Candidate Generation ---


def test_candidate_generator_next_to_produces_all_cardinal_candidates() -> None:
    cmd = CommandService(config_path=LANGUAGE_CFG)
    gen = CandidateGenerator(PlanningConfig.from_json(PLANNING_CFG), CandidateGenerationConfig.from_json(STAGE7_CFG))
    scene = _sample_scene()
    pr = cmd.process_instruction("Move the red cube next to the blue cube", scene_observation=scene)
    cands = gen.generate_candidates(pr, scene, RobotPlanningState((0.5545, 0.0, 0.6245)))
    assert len(cands) == 4
    strategies = {c.strategy for c in cands}
    assert strategies == {"NEXT_TO_RIGHT", "NEXT_TO_LEFT", "NEXT_TO_FRONT", "NEXT_TO_BEHIND"}


def test_candidate_generator_directional_and_relative_clearance_variants() -> None:
    cmd = CommandService(config_path=LANGUAGE_CFG)
    gen = CandidateGenerator(PlanningConfig.from_json(PLANNING_CFG), CandidateGenerationConfig.from_json(STAGE7_CFG))
    scene = _sample_scene()
    pr_rel = cmd.process_instruction("Move the nearest object to the left", scene_observation=scene)
    cands_rel = gen.generate_candidates(pr_rel, scene, RobotPlanningState((0.5545, 0.0, 0.6245)))
    assert len(cands_rel) >= 2
    assert cands_rel[0].candidate_id.startswith("cand_01_")


def test_candidate_generator_container_single_and_all_orderings() -> None:
    cmd = CommandService(config_path=LANGUAGE_CFG)
    gen = CandidateGenerator(PlanningConfig.from_json(PLANNING_CFG), CandidateGenerationConfig.from_json(STAGE7_CFG))
    scene = _sample_scene()
    pr_single = cmd.process_instruction("Pick up the yellow cube and place it inside the container", scene)
    cands_single = gen.generate_candidates(pr_single, scene, RobotPlanningState((0.5545, 0.0, 0.6245)))
    assert len(cands_single) == 4

    pr_all = cmd.process_instruction("Put all cubes inside the container", scene)
    cands_all = gen.generate_candidates(pr_all, scene, RobotPlanningState((0.5545, 0.0, 0.6245)))
    assert len(cands_all) == 4
    seqs = [tuple(c.metadata["sequence"]) for c in cands_all]
    assert len(set(seqs)) >= 3


def test_candidate_generator_assigns_deterministic_ids_and_preserves_metadata() -> None:
    cmd = CommandService(config_path=LANGUAGE_CFG)
    gen = CandidateGenerator(PlanningConfig.from_json(PLANNING_CFG), CandidateGenerationConfig.from_json(STAGE7_CFG))
    scene = _sample_scene()
    pr = cmd.process_instruction("Move the red cube next to the blue cube", scene)
    c1 = gen.generate_candidates(pr, scene, RobotPlanningState((0.5545, 0.0, 0.6245)))
    c2 = gen.generate_candidates(pr, scene, RobotPlanningState((0.5545, 0.0, 0.6245)))
    assert [c.candidate_id for c in c1] == [c.candidate_id for c in c2]
    for c in c1:
        assert c.subject_object_id == "cube_red"
        assert c.destination_object_id == "cube_blue"
        assert c.action_plan.original_instruction == "Move the red cube next to the blue cube"


def test_candidate_generator_rejects_invalid_and_ambiguous_inputs() -> None:
    cmd = CommandService(config_path=LANGUAGE_CFG)
    gen = CandidateGenerator(PlanningConfig.from_json(PLANNING_CFG))
    scene = _sample_scene()
    bad_pr = cmd.process_instruction("Move it there", scene)
    assert gen.generate_candidates(bad_pr, scene, RobotPlanningState((0.55, 0.0, 0.62))) == []


# --- B. Geometric Validation ---


def test_candidate_generator_excludes_blocked_directions_around_crowded_cube() -> None:
    cmd = CommandService(config_path=LANGUAGE_CFG)
    gen = CandidateGenerator(PlanningConfig.from_json(PLANNING_CFG))
    # Block overview-camera RIGHT around cube_blue with cube_yellow.
    crowded = _sample_scene(yellow_xy=(0.62, -0.07))
    pr = cmd.process_instruction("Move the red cube next to the blue cube", crowded)
    cands = gen.generate_candidates(pr, crowded, RobotPlanningState((0.5545, 0.0, 0.6245)))
    assert "NEXT_TO_RIGHT" not in {c.strategy for c in cands}
    assert len(cands) >= 2


def test_all_generated_candidates_pass_stage4_feasibility_checks() -> None:
    cmd = CommandService(config_path=LANGUAGE_CFG)
    gen = CandidateGenerator(PlanningConfig.from_json(PLANNING_CFG))
    scene = _sample_scene()
    pr = cmd.process_instruction("Move the red cube next to the blue cube", scene)
    cands = gen.generate_candidates(pr, scene, RobotPlanningState((0.5545, 0.0, 0.6245)))
    for c in cands:
        assert c.is_geometrically_feasible is True
        assert c.action_plan.status == PlanningStatus.SUCCESS


def test_risk_scorer_rejects_geometrically_infeasible_candidate() -> None:
    cmd = CommandService(config_path=LANGUAGE_CFG)
    gen = CandidateGenerator(PlanningConfig.from_json(PLANNING_CFG))
    scene = _sample_scene()
    pr = cmd.process_instruction("Move the red cube next to the blue cube", scene)
    base_cand = gen.generate_candidates(pr, scene, RobotPlanningState((0.5545, 0.0, 0.6245)))[0]
    infeasible = replace(base_cand, is_geometrically_feasible=False)
    ev = CandidateEvaluation(base_cand.candidate_id, None, 0.0, 0.0, 0.001, {}, 0.5, "FEASIBLE")
    ranked = RiskAwareScorer().score_and_rank([infeasible], [ev])
    assert ranked[0].rejected is True
    assert ranked[0].total_cost == float("inf")


# --- C. Candidate World-Model Evaluation & Checkpoint Verification ---


def test_checkpoint_verifier_fails_explicitly_on_missing_or_incompatible_checkpoints(tmp_path: Path) -> None:
    with pytest.raises(CheckpointVerificationError):
        verify_world_model_checkpoints(tmp_path / "does_not_exist")

    bad_dir = tmp_path / "bad_ckpt"
    bad_dir.mkdir()
    (bad_dir / "ensemble_config.json").write_text(json.dumps({"schema_version": "0.0.1"}), encoding="utf-8")
    (bad_dir / "normalizers.json").write_text(json.dumps({"schema_version": "1.0.0"}), encoding="utf-8")
    with pytest.raises(CheckpointVerificationError):
        verify_world_model_checkpoints(bad_dir)

    meta = verify_world_model_checkpoints(CKPT_DIR)
    assert meta["schema_version"] == "1.0.0" and meta["num_members"] == 3


def test_candidate_evaluator_runs_bounded_half_second_rollout_from_runtime_obs(sim_runner: SimulationRunner) -> None:
    predictor = WorldModelPredictor.from_checkpoint_dir(CKPT_DIR, device="auto", robot_model=sim_runner.model)
    evaluator = CandidateWorldModelEvaluator(predictor, sim_runner.model, stage7_config_path=STAGE7_CFG)
    cmd = CommandService(config_path=LANGUAGE_CFG)
    scene = _sample_scene()
    pr = cmd.process_instruction("Move the red cube next to the blue cube", scene)
    cands = CandidateGenerator(PlanningConfig.from_json(PLANNING_CFG)).generate_candidates(
        pr, scene, RobotPlanningState((0.5545, 0.0, 0.6245))
    )
    ws, evals = evaluator.evaluate_all(cands, scene, _sample_robot_state())
    assert ws.observation_source == "runtime_camera"
    assert len(evals) == len(cands)
    for ev in evals:
        assert ev.prediction_horizon <= 0.50 + 1e-6
        assert ev.predicted_final_state is not None


def test_candidate_evaluator_detects_predicted_collision_risk_near_neighbor(sim_runner: SimulationRunner) -> None:
    predictor = WorldModelPredictor.from_checkpoint_dir(CKPT_DIR, device="auto", robot_model=sim_runner.model)
    evaluator = CandidateWorldModelEvaluator(predictor, sim_runner.model, stage7_config_path=STAGE7_CFG)
    cmd = CommandService(config_path=LANGUAGE_CFG)
    scene = _sample_scene()
    pr = cmd.process_instruction("Move the red cube next to the blue cube", scene)
    cand = CandidateGenerator(PlanningConfig.from_json(PLANNING_CFG)).generate_candidates(
        pr, scene, RobotPlanningState((0.5545, 0.0, 0.6245))
    )[0]
    # Place cube_yellow directly at candidate's placement pose in the current runtime scene!
    tgt_xy = cand.primary_placement_pose[:2]
    colliding_scene = _sample_scene(yellow_xy=tgt_xy)
    ws = RuntimeObservationEncoder().encode_world_state(colliding_scene, _sample_robot_state())
    ev = evaluator.evaluate_candidate(cand, ws)
    assert ev.predicted_collision_risk >= 0.85
    assert ev.feasibility_status == "COLLISION_RISK_REJECTED"


def test_candidate_evaluator_records_goal_distance_and_method_used(sim_runner: SimulationRunner) -> None:
    predictor = WorldModelPredictor.from_checkpoint_dir(CKPT_DIR, device="auto", robot_model=sim_runner.model)
    evaluator = CandidateWorldModelEvaluator(predictor, sim_runner.model, stage7_config_path=STAGE7_CFG)
    cmd = CommandService(config_path=LANGUAGE_CFG)
    scene = _sample_scene()
    pr = cmd.process_instruction("Move the red cube next to the blue cube", scene)
    cand = CandidateGenerator(PlanningConfig.from_json(PLANNING_CFG)).generate_candidates(
        pr, scene, RobotPlanningState((0.5545, 0.0, 0.6245))
    )[0]
    _, evals = evaluator.evaluate_all([cand], scene, _sample_robot_state())
    assert evals[0].prediction_method_used == PredictionMethod.LEARNED_WORLD_MODEL.value
    assert evals[0].predicted_goal_distance >= 0.0


# --- D. Ensemble Uncertainty & E. Prediction Policy ---


def test_candidate_evaluator_flags_high_ensemble_uncertainty(sim_runner: SimulationRunner) -> None:
    predictor = WorldModelPredictor.from_checkpoint_dir(CKPT_DIR, device="auto", robot_model=sim_runner.model)
    # Set super strict policy threshold so evaluator marks HIGH_UNCERTAINTY_WARNING
    evaluator = CandidateWorldModelEvaluator(predictor, sim_runner.model, stage7_config_path=STAGE7_CFG)
    evaluator.high_unc_threshold_m = 1e-6
    cmd = CommandService(config_path=LANGUAGE_CFG)
    scene = _sample_scene()
    pr = cmd.process_instruction("Move the red cube next to the blue cube", scene)
    cand = CandidateGenerator(PlanningConfig.from_json(PLANNING_CFG)).generate_candidates(
        pr, scene, RobotPlanningState((0.5545, 0.0, 0.6245))
    )[0]
    _, evals = evaluator.evaluate_all([cand], scene, _sample_robot_state())
    assert evals[0].feasibility_status == "HIGH_UNCERTAINTY_WARNING"


def test_risk_scorer_penalizes_uncertainty_and_rejects_above_hard_threshold() -> None:
    cmd = CommandService(config_path=LANGUAGE_CFG)
    scene = _sample_scene()
    pr = cmd.process_instruction("Move the red cube next to the blue cube", scene)
    cands = CandidateGenerator(PlanningConfig.from_json(PLANNING_CFG)).generate_candidates(
        pr, scene, RobotPlanningState((0.5545, 0.0, 0.6245))
    )[:3]
    c0, c1, c2 = [replace(c, estimated_motion_distance_m=0.50) for c in cands]
    ev_low_u = CandidateEvaluation(c0.candidate_id, None, 0.005, 0.0, 0.0005, {}, 0.5, "FEASIBLE")
    ev_high_u = CandidateEvaluation(c1.candidate_id, None, 0.005, 0.0, 0.010, {}, 0.5, "HIGH_UNCERTAINTY_WARNING")
    ev_reject = CandidateEvaluation(c2.candidate_id, None, 0.001, 0.0, 0.050, {}, 0.5, "HIGH_UNCERTAINTY_WARNING")
    ranked = RiskAwareScorer(RiskScoringConfig.from_json(STAGE7_CFG)).score_and_rank(
        [c0, c1, c2], [ev_low_u, ev_high_u, ev_reject]
    )
    assert ranked[0].candidate.candidate_id == c0.candidate_id
    assert ranked[1].candidate.candidate_id == c1.candidate_id
    assert ranked[2].rejected is True


def test_prediction_policy_uses_geometry_for_close_gripper_and_verify() -> None:
    pol = BaselineAwarePredictionPolicy(PredictionPolicyConfig.from_json(STAGE7_CFG))
    d_close = pol.select_method(PrimitiveAction.CLOSE_GRIPPER, horizon_s=0.10)
    d_ver = pol.select_method(PrimitiveAction.VERIFY_PLACEMENT, horizon_s=0.10)
    assert d_close.method == PredictionMethod.GEOMETRY_ONLY_FALLBACK
    assert d_ver.method == PredictionMethod.GEOMETRY_ONLY_FALLBACK


def test_prediction_policy_uses_constant_velocity_for_short_transport() -> None:
    pol = BaselineAwarePredictionPolicy(PredictionPolicyConfig.from_json(STAGE7_CFG))
    d_cv = pol.select_method(PrimitiveAction.MOVE_TO_TARGET, horizon_s=0.10, velocity_estimated=True)
    d_pers = pol.select_method(PrimitiveAction.MOVE_TO_TARGET, horizon_s=0.10, velocity_estimated=False)
    assert d_cv.method == PredictionMethod.CONSTANT_VELOCITY_BASELINE
    assert d_pers.method == PredictionMethod.PERSISTENCE_BASELINE


def test_prediction_policy_uses_learned_model_for_lift_place_and_half_second_rollouts() -> None:
    pol = BaselineAwarePredictionPolicy(PredictionPolicyConfig.from_json(STAGE7_CFG))
    assert pol.select_method(PrimitiveAction.LIFT_OBJECT, horizon_s=0.10).method == PredictionMethod.LEARNED_WORLD_MODEL
    assert pol.select_method(PrimitiveAction.DESCEND_TO_PLACE, horizon_s=0.10).method == PredictionMethod.LEARNED_WORLD_MODEL
    assert pol.select_method(PrimitiveAction.MOVE_TO_TARGET, horizon_s=0.50).method == PredictionMethod.LEARNED_WORLD_MODEL


def test_prediction_policy_falls_back_on_occlusion_or_consecutive_high_residuals() -> None:
    pol = BaselineAwarePredictionPolicy(PredictionPolicyConfig.from_json(STAGE7_CFG))
    assert pol.select_method(PrimitiveAction.LIFT_OBJECT, horizon_s=0.50, object_visible=False).method == PredictionMethod.GEOMETRY_ONLY_FALLBACK
    assert pol.select_method(PrimitiveAction.LIFT_OBJECT, horizon_s=0.50, consecutive_high_residuals=2).method == PredictionMethod.GEOMETRY_ONLY_FALLBACK


# --- F. Candidate Scoring & Hard Rejection ---


def test_risk_scorer_normalized_weighted_cost_and_deterministic_tie_break() -> None:
    cmd = CommandService(config_path=LANGUAGE_CFG)
    scene = _sample_scene()
    pr = cmd.process_instruction("Move the red cube next to the blue cube", scene)
    cands = CandidateGenerator(PlanningConfig.from_json(PLANNING_CFG)).generate_candidates(
        pr, scene, RobotPlanningState((0.5545, 0.0, 0.6245))
    )[:2]
    c0 = replace(cands[0], estimated_motion_distance_m=0.5)
    c1 = replace(cands[1], estimated_motion_distance_m=0.5)
    evs = [
        CandidateEvaluation(c0.candidate_id, None, 0.01, 0.0, 0.001, {}, 0.5, "FEASIBLE"),
        CandidateEvaluation(c1.candidate_id, None, 0.01, 0.0, 0.001, {}, 0.5, "FEASIBLE"),
    ]
    r1 = RiskAwareScorer().score_and_rank([c0, c1], evs)
    r2 = RiskAwareScorer().score_and_rank([c1, c0], [evs[1], evs[0]])
    assert [x.candidate.candidate_id for x in r1] == [x.candidate.candidate_id for x in r2]


def test_risk_scorer_never_selects_collision_risk_candidate_even_with_low_goal_cost() -> None:
    cmd = CommandService(config_path=LANGUAGE_CFG)
    scene = _sample_scene()
    pr = cmd.process_instruction("Move the red cube next to the blue cube", scene)
    c0, c1 = CandidateGenerator(PlanningConfig.from_json(PLANNING_CFG)).generate_candidates(
        pr, scene, RobotPlanningState((0.5545, 0.0, 0.6245))
    )[:2]
    ev_col = CandidateEvaluation(c0.candidate_id, None, 0.0, 0.95, 0.0001, {}, 0.5, "COLLISION_RISK_REJECTED")
    ev_ok = CandidateEvaluation(c1.candidate_id, None, 0.05, 0.0, 0.002, {}, 0.5, "FEASIBLE")
    ranked = RiskAwareScorer().score_and_rank([c0, c1], [ev_col, ev_ok])
    assert ranked[0].candidate.candidate_id == c1.candidate_id and ranked[0].rejected is False
    assert ranked[1].candidate.candidate_id == c0.candidate_id and ranked[1].rejected is True


def test_risk_scorer_prefers_lower_risk_and_lower_motion_cost() -> None:
    cmd = CommandService(config_path=LANGUAGE_CFG)
    scene = _sample_scene()
    pr = cmd.process_instruction("Move the red cube next to the blue cube", scene)
    c0, c1 = CandidateGenerator(PlanningConfig.from_json(PLANNING_CFG)).generate_candidates(
        pr, scene, RobotPlanningState((0.5545, 0.0, 0.6245))
    )[:2]
    c_far = replace(c0, estimated_motion_distance_m=2.0)
    c_near = replace(c1, estimated_motion_distance_m=0.3)
    evs = [
        CandidateEvaluation(c_far.candidate_id, None, 0.01, 0.2, 0.001, {}, 0.5, "FEASIBLE"),
        CandidateEvaluation(c_near.candidate_id, None, 0.01, 0.0, 0.001, {}, 0.5, "FEASIBLE"),
    ]
    ranked = RiskAwareScorer().score_and_rank([c_far, c_near], evs)
    assert ranked[0].candidate.candidate_id == c_near.candidate_id


# --- G. Receding-Horizon Execution & H. Prediction Residual Monitoring ---


def test_closed_loop_executor_reobserves_after_pick_and_place_segments(mujoco_bundle) -> None:
    runner, cam, sm, manip, svc = mujoco_bundle
    cam_obs = cam.capture_observation()
    scene = sm.detect_scene(cam_obs.rgb, cam_obs.depth, cam_obs.camera_params, cam_obs.timestamp)

    cap_calls = 0
    orig_cap = manip.capture_scene_observation

    def tracked_cap():
        nonlocal cap_calls
        cap_calls += 1
        return orig_cap()

    manip.capture_scene_observation = tracked_cap
    rep = svc.execute_instruction("Pick up the red cube", initial_observation=scene, save_log=False)
    assert rep.success is True
    assert cap_calls >= 2  # lift + post-pick re-grounding


def test_closed_loop_executor_end_to_end_pick_and_place_in_mujoco(mujoco_bundle) -> None:
    _, cam, sm, _, svc = mujoco_bundle
    cam_obs = cam.capture_observation()
    scene = sm.detect_scene(cam_obs.rgb, cam_obs.depth, cam_obs.camera_params, cam_obs.timestamp)
    rep = svc.execute_instruction("Move the nearest object to the left", initial_observation=scene, save_log=False)
    assert rep.success is True
    assert rep.status == "SUCCESS"
    assert rep.execution_result is not None
    assert len(rep.execution_result.phase_traces) == 2
    assert len(rep.execution_result.residual_records) == 1


def test_prediction_monitor_accurate_residual_resets_consecutive_counter() -> None:
    mon = PredictionMonitor(PredictionMonitorConfig(position_residual_threshold_m=0.04, fallback_after_consecutive_high_residuals=2))
    enc = RuntimeObservationEncoder()
    ws0 = enc.encode_world_state(_sample_scene(red_xy=(0.44, -0.20)), _sample_robot_state())
    ws1 = enc.encode_world_state(_sample_scene(red_xy=(0.50, -0.20)), _sample_robot_state())
    pred = PredictedWorldState(1.1, ws1.objects, 0.10, {"max_position_std_m": 0.001})
    rec = mon.evaluate_residual("PLACE", "DESCEND_TO_PLACE", "cube_red", ws0, pred, ws1, expected_target_position=(0.50, -0.20, 0.025))
    assert rec.is_inaccurate is False
    assert mon.consecutive_high_residuals == 0


def test_prediction_monitor_high_residual_does_not_throw_collision_and_logs_history() -> None:
    mon = PredictionMonitor(PredictionMonitorConfig(position_residual_threshold_m=0.03, fallback_after_consecutive_high_residuals=2))
    enc = RuntimeObservationEncoder()
    ws0 = enc.encode_world_state(_sample_scene(red_xy=(0.44, -0.20)), _sample_robot_state())
    ws_obs = enc.encode_world_state(_sample_scene(red_xy=(0.60, -0.20)), _sample_robot_state())
    pred = PredictedWorldState(1.1, ws0.objects, 0.10, {"max_position_std_m": 0.002})
    rec = mon.evaluate_residual("PLACE", "DESCEND_TO_PLACE", "cube_red", ws0, pred, ws_obs, expected_target_position=(0.44, -0.20, 0.025))
    assert rec.is_inaccurate is True
    assert rec.replan_recommended is True
    assert rec.max_position_residual_m == pytest.approx(0.16, abs=1e-3)
    assert "not a hardware/collision fault" in rec.note
    assert len(mon.history) == 1


def test_prediction_monitor_triggers_geometric_fallback_after_consecutive_high_residuals() -> None:
    mon = PredictionMonitor(PredictionMonitorConfig(position_residual_threshold_m=0.03, fallback_after_consecutive_high_residuals=2))
    enc = RuntimeObservationEncoder()
    ws0 = enc.encode_world_state(_sample_scene(red_xy=(0.44, -0.20)), _sample_robot_state())
    ws_obs = enc.encode_world_state(_sample_scene(red_xy=(0.60, -0.20)), _sample_robot_state())
    pred = PredictedWorldState(1.1, ws0.objects, 0.10, {"max_position_std_m": 0.002})
    r1 = mon.evaluate_residual("PLACE", "DESCEND_TO_PLACE", "cube_red", ws0, pred, ws_obs, (0.44, -0.20, 0.025))
    r2 = mon.evaluate_residual("PLACE", "DESCEND_TO_PLACE", "cube_red", ws0, pred, ws_obs, (0.44, -0.20, 0.025))
    assert r1.fallback_to_geometric is False
    assert r2.fallback_to_geometric is True


# --- I–N. Recovery Scenarios (A..G) + Safety Invariants ---


def test_recovery_object_displaced_reobserves_and_replans(mujoco_bundle) -> None:
    runner, cam, sm, _, svc = mujoco_bundle
    cam_obs = cam.capture_observation()
    init_scene = sm.detect_scene(cam_obs.rgb, cam_obs.depth, cam_obs.camera_params, cam_obs.timestamp)

    shifted = {"done": False}

    def shift_red_before_pick(task_num, task):
        if not shifted["done"]:
            shifted["done"] = True
            p = runner.env.get_cube_state("cube_red").position
            runner.env.set_cube_pose("cube_red", (float(p[0]) - 0.05, float(p[1]) - 0.04, float(p[2])))
            runner.run_headless(num_steps=20)

    rep = svc.execute_instruction(
        "Move the red cube to the left",
        initial_observation=init_scene,
        pre_pick_hook=shift_red_before_pick,
        save_log=False,
    )
    assert rep.success is True
    assert rep.status == "SUCCESS"


def test_recovery_occupied_target_switches_to_alternative_candidate(mujoco_bundle) -> None:
    runner, cam, sm, _, svc = mujoco_bundle
    cam_obs = cam.capture_observation()
    init_scene = sm.detect_scene(cam_obs.rgb, cam_obs.depth, cam_obs.camera_params, cam_obs.timestamp)

    occupied = {"done": False}

    def occupy_slot_before_place(task_num, task):
        if not occupied["done"] and task.placement_pose is not None:
            occupied["done"] = True
            tp = task.placement_pose.as_tuple()
            runner.env.set_cube_pose("cube_green", (tp[0], tp[1], 0.025))
            runner.run_headless(num_steps=20)

    rep = svc.execute_instruction(
        "Move the red cube next to the blue cube",
        initial_observation=init_scene,
        pre_place_hook=occupy_slot_before_place,
        save_log=False,
    )
    assert rep.success is True
    assert rep.execution_result is not None
    assert rep.execution_result.recovery_attempts >= 1
    assert rep.execution_result.recovery_records[0]["diagnosis"] == RecoveryScenario.TARGET_OCCUPIED.value


def test_recovery_high_prediction_residual_triggers_geometric_fallback() -> None:
    rm = RecoveryManager(CommandService(config_path=LANGUAGE_CFG), PlanningConfig.from_json(PLANNING_CFG), max_recovery_attempts=3)
    mon = PredictionMonitor()
    enc = RuntimeObservationEncoder()
    ws0 = enc.encode_world_state(_sample_scene(), _sample_robot_state())
    ws_obs = enc.encode_world_state(_sample_scene(red_xy=(0.60, -0.20)), _sample_robot_state())
    pred = PredictedWorldState(1.1, ws0.objects, 0.10, {})
    rrec = mon.evaluate_residual("PLACE", "DESCEND_TO_PLACE", "cube_red", ws0, pred, ws_obs, (0.44, -0.20, 0.025))
    res = rm.diagnose_and_recover(
        failure_status="VERIFICATION_FAILED",
        failure_reason="Residual mismatch",
        instruction="Move the red cube to the left",
        subject_object_id="cube_red",
        fresh_observation=_sample_scene(),
        ee_position=(0.55, 0.0, 0.62),
        attempt_number=1,
        residual_record=rrec,
    )
    assert res.recovered is True
    assert res.diagnosis == RecoveryScenario.HIGH_PREDICTION_RESIDUAL
    assert res.selected_recovery_action == RecoveryAction.GEOMETRIC_FALLBACK_REPLAN


def test_recovery_failed_grasp_triggers_bounded_grasp_retry() -> None:
    rm = RecoveryManager(CommandService(config_path=LANGUAGE_CFG), PlanningConfig.from_json(PLANNING_CFG), max_recovery_attempts=3)
    res = rm.diagnose_and_recover(
        failure_status="GRASP_FAILED",
        failure_reason="Insufficient finger contact on cube_red",
        instruction="Pick up the red cube",
        subject_object_id="cube_red",
        fresh_observation=_sample_scene(),
        ee_position=(0.55, 0.0, 0.62),
        attempt_number=1,
    )
    assert res.recovered is True
    assert res.diagnosis == RecoveryScenario.GRASP_FAILED
    assert res.selected_recovery_action == RecoveryAction.BOUNDED_GRASP_RETRY


def test_recovery_dropped_object_replans_only_when_visible_in_fresh_frame() -> None:
    rm = RecoveryManager(CommandService(config_path=LANGUAGE_CFG), PlanningConfig.from_json(PLANNING_CFG), max_recovery_attempts=3)
    res_vis = rm.diagnose_and_recover(
        failure_status="SAFETY_STOP",
        failure_reason="Held object 'cube_red' lost finger grasp contact (dropped during transport).",
        instruction="Pick up the red cube",
        subject_object_id="cube_red",
        fresh_observation=_sample_scene(include_red=True),
        ee_position=(0.55, 0.0, 0.62),
        attempt_number=1,
    )
    assert res_vis.recovered is True and res_vis.diagnosis == RecoveryScenario.OBJECT_DROPPED

    res_missing = rm.diagnose_and_recover(
        failure_status="SAFETY_STOP",
        failure_reason="Held object 'cube_red' lost finger grasp contact (dropped during transport).",
        instruction="Pick up the red cube",
        subject_object_id="cube_red",
        fresh_observation=_sample_scene(include_red=False),
        ee_position=(0.55, 0.0, 0.62),
        attempt_number=1,
    )
    assert res_missing.recovered is False and res_missing.final_status == "INCONCLUSIVE"


def test_recovery_occluded_object_never_invents_pose_returns_inconclusive() -> None:
    rm = RecoveryManager(CommandService(config_path=LANGUAGE_CFG), PlanningConfig.from_json(PLANNING_CFG), max_recovery_attempts=3)
    res = rm.diagnose_and_recover(
        failure_status="FAILED",
        failure_reason="Target 'cube_red' was not detected in camera view",
        instruction="Pick up the red cube",
        subject_object_id="cube_red",
        fresh_observation=_sample_scene(include_red=False),
        ee_position=(0.55, 0.0, 0.62),
        attempt_number=1,
    )
    assert res.recovered is False
    assert res.diagnosis == RecoveryScenario.OBJECT_OCCLUDED
    assert res.final_status == "INCONCLUSIVE"
    assert res.replacement_plan is None


def test_recovery_attempt_limit_prevents_infinite_loops() -> None:
    rm = RecoveryManager(CommandService(config_path=LANGUAGE_CFG), PlanningConfig.from_json(PLANNING_CFG), max_recovery_attempts=2)
    res = rm.diagnose_and_recover(
        failure_status="GRASP_FAILED",
        failure_reason="Failed again",
        instruction="Pick up the red cube",
        subject_object_id="cube_red",
        fresh_observation=_sample_scene(),
        ee_position=(0.55, 0.0, 0.62),
        attempt_number=3,
    )
    assert res.recovered is False
    assert res.final_status == "RECOVERY_EXHAUSTED"


def test_recovery_respects_safety_stop_without_blind_resumption() -> None:
    rm = RecoveryManager(CommandService(config_path=LANGUAGE_CFG), PlanningConfig.from_json(PLANNING_CFG), max_recovery_attempts=3)
    res = rm.diagnose_and_recover(
        failure_status="SAFETY_STOP",
        failure_reason="Unexpected ROBOT_ENV collision between hand and container_wall_front",
        instruction="Move the red cube next to the blue cube",
        subject_object_id="cube_red",
        fresh_observation=_sample_scene(),
        ee_position=(0.55, 0.0, 0.62),
        attempt_number=1,
    )
    assert res.recovered is False
    assert res.diagnosis == RecoveryScenario.UNEXPECTED_COLLISION
    assert res.selected_recovery_action == RecoveryAction.SAFETY_STOP_HALT
    assert res.final_status == "SAFETY_STOP"


# --- O–S. Integration, Runtime Ground-Truth Isolation & Serialization ---


def test_model_based_planner_selects_and_explains_ranked_candidates_in_mujoco(sim_runner: SimulationRunner) -> None:
    planner = ModelBasedPlanner(robot_model=sim_runner.model, stage7_config_path=STAGE7_CFG)
    rstate = read_robot_state(sim_runner.model, sim_runner.data)
    res = create_model_based_plan("Move the red cube next to the blue cube", _sample_scene(), rstate, planner=planner)
    assert res.status == PlanningStatus.SUCCESS
    assert res.selected_candidate is not None
    assert res.selected_plan is not None
    assert len(res.ranked_candidates) == 4
    assert res.ranked_candidates[0].rank == 1


def test_runtime_candidate_evaluation_works_without_ground_truth_positions(sim_runner: SimulationRunner) -> None:
    cam = MuJoCoCamera(sim_runner.model, sim_runner.data, camera_name="overview")
    try:
        obs_raw = cam.capture_observation()
        scene = SceneUnderstanding(config_path=PERCEPTION_CFG).detect_scene(
            obs_raw.rgb, obs_raw.depth, obs_raw.camera_params, obs_raw.timestamp
        )
        # Shift true hidden MuJoCo cube AFTER perception; runtime planner must plan from camera SceneObservation ONLY!
        sim_runner.env.set_cube_pose("cube_red", (0.35, -0.35, 0.025))
        rstate = read_robot_state(sim_runner.model, sim_runner.data)
        planner = ModelBasedPlanner(robot_model=sim_runner.model, stage7_config_path=STAGE7_CFG)
        res = planner.create_plan("Pick up the red cube", scene, rstate)
        assert res.initial_world_state is not None
        assert res.initial_world_state.observation_source == "runtime_camera"
        red_ws_x = res.initial_world_state.get_object("cube_red").position_world[0]  # type: ignore[union-attr]
        assert abs(red_ws_x - 0.44) < 0.02  # Came from RGB-D frame, NOT shifted hidden 0.35 qpos!
    finally:
        cam.close()


def test_decision_execution_service_end_to_end_next_to_in_mujoco(mujoco_bundle, tmp_path: Path) -> None:
    _, cam, sm, _, svc = mujoco_bundle
    cam_obs = cam.capture_observation()
    scene = sm.detect_scene(cam_obs.rgb, cam_obs.depth, cam_obs.camera_params, cam_obs.timestamp)
    rep = svc.execute_instruction(
        "Move the red cube next to the blue cube",
        initial_observation=scene,
        save_log=True,
        log_dir=tmp_path,
    )
    assert rep.success is True
    assert rep.log_path is not None and Path(rep.log_path).is_file()
    assert len(rep.planning_result.ranked_candidates) == 4


def test_decision_execution_service_end_to_end_multi_cube_container_in_mujoco(mujoco_bundle) -> None:
    _, cam, sm, _, svc = mujoco_bundle
    cam_obs = cam.capture_observation()
    scene = sm.detect_scene(cam_obs.rgb, cam_obs.depth, cam_obs.camera_params, cam_obs.timestamp)
    rep = svc.execute_instruction("Put all cubes inside the container", initial_observation=scene, save_log=False)
    assert rep.success is True
    assert rep.execution_result is not None
    assert rep.execution_result.completed_tasks == 4


def test_decision_report_and_plan_result_json_serialization(sim_runner: SimulationRunner) -> None:
    planner = ModelBasedPlanner(robot_model=sim_runner.model, stage7_config_path=STAGE7_CFG)
    res = planner.create_plan("Pick up the red cube", _sample_scene(), read_robot_state(sim_runner.model, sim_runner.data))
    parsed = json.loads(res.to_json())
    assert parsed["status"] == "SUCCESS"
    assert parsed["num_candidates_generated"] == 1


def test_stage7_visualization_renders_candidates_and_saves_png(tmp_path: Path, sim_runner: SimulationRunner) -> None:
    cam = MuJoCoCamera(sim_runner.model, sim_runner.data, camera_name="overview")
    try:
        obs_raw = cam.capture_observation()
        scene = SceneUnderstanding(config_path=PERCEPTION_CFG).detect_scene(
            obs_raw.rgb, obs_raw.depth, obs_raw.camera_params, obs_raw.timestamp
        )
        planner = ModelBasedPlanner(robot_model=sim_runner.model, stage7_config_path=STAGE7_CFG)
        res = planner.create_plan("Move the red cube next to the blue cube", scene, read_robot_state(sim_runner.model, sim_runner.data))
        out = save_stage7_decision_visualization(
            tmp_path / "dec_preview.png",
            rgb=obs_raw.rgb,
            camera_params=obs_raw.camera_params,
            ranked_candidates=res.ranked_candidates,
            final_observation=scene,
        )
        assert out.is_file() and out.stat().st_size > 2000
    finally:
        cam.close()


def test_stage7_config_file_loads_all_sections_cleanly() -> None:
    raw = json.loads(STAGE7_CFG.read_text(encoding="utf-8"))
    for key in (
        "checkpoint",
        "candidate_generation",
        "prediction",
        "prediction_policy",
        "risk_scoring",
        "prediction_monitor",
        "closed_loop_execution",
    ):
        assert key in raw


def test_paired_evaluation_runner_smoke_on_single_trial(tmp_path: Path) -> None:
    spec = PairedTrialSpec("smoke_01", "next_to", "Move the red cube next to the blue cube", {})
    rep = run_paired_evaluation([spec], output_report_path=tmp_path / "paired_smoke.json")
    assert (tmp_path / "paired_smoke.json").is_file()
    assert rep["num_paired_trials"] == 1
    assert rep["trials"][0]["baseline_stage4_5b"]["success"] is True
    assert rep["trials"][0]["model_based_stage7"]["success"] is True
