"""Stage 6 tests for Predictive World Model schemas, encoders, data, training, ensemble, and inference."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from language import CommandService
from perception import CameraParameters, MuJoCoCamera, ObjectDetection, SceneObservation, SceneUnderstanding
from planning import PlanningConfig, RobotPlanningState, create_plan
from planning.schemas import PrimitiveAction
from robotics import RobotState, read_robot_state
from simulation import SimulationRunner, load_stage1_config
from world_model import (
    ACTION_DIM,
    CUBE_ORDER,
    STATE_DIM,
    ActionConditionedDynamicsMLP,
    ActionEncoder,
    ActionFeatureNormalizer,
    ConstantVelocityBaseline,
    DataCollectionConfig,
    DynamicsModelConfig,
    OfflineSimulatorStateReader,
    PersistenceBaseline,
    PlanningWorldModelAdapter,
    PredictedWorldState,
    PredictionResult,
    RobotAction,
    RuntimeObservationEncoder,
    StateFeatureEncoder,
    StateFeatureNormalizer,
    TrainingConfig,
    WorldModelEnsemble,
    WorldModelPredictor,
    WorldObjectState,
    WorldState,
    collect_world_model_dataset,
    evaluate_world_model,
    masked_dynamics_loss,
    prepare_episode_splits,
    render_world_model_prediction_overlay,
    save_prediction_comparison_image,
    select_torch_device,
    train_single_member,
    train_world_model_ensemble,
    validate_transition_arrays,
)
from world_model.action_encoder import PRIMITIVE_ACTION_ORDER

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _make_sample_objects(offset_x: float = 0.0, missing_yellow: bool = False) -> list[WorldObjectState]:
    base = [
        ("cube_red", (0.44 + offset_x, -0.20, 0.025), (0.01, 0.0, 0.0), True),
        ("cube_blue", (0.56, -0.14, 0.025), (0.0, 0.0, 0.0), True),
        ("cube_green", (0.44, 0.04, 0.025), (0.0, 0.0, 0.0), True),
        ("cube_yellow", (0.58, 0.02, 0.025), (0.0, 0.0, 0.0), not missing_yellow),
    ]
    return [
        WorldObjectState(
            object_id=cid,
            position_world=(0.0, 0.0, 0.0) if not vis else pos,
            linear_velocity=(0.0, 0.0, 0.0) if not vis else vel,
            visible=vis,
            object_type="cube",
        )
        for cid, pos, vel, vis in base
    ]


def _make_sample_world_state(ts: float = 1.0, offset_x: float = 0.0, missing_yellow: bool = False) -> WorldState:
    return WorldState(
        timestamp=ts,
        objects=_make_sample_objects(offset_x=offset_x, missing_yellow=missing_yellow),
        robot_joint_positions=(0.0, 0.0, 0.0, -1.57, 0.0, 1.57, -0.785),
        robot_joint_velocities=(0.0,) * 7,
        end_effector_position=(0.5545, 0.0, 0.6245),
        end_effector_orientation=((0.0, 1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, -1.0)),
        gripper_width=0.080,
        observation_validity={"cube_red_visible": True},
        observation_source="runtime_camera",
    )


def _make_sample_action(
    prim: PrimitiveAction = PrimitiveAction.MOVE_TO_TARGET,
    subj: str | None = "cube_red",
) -> RobotAction:
    return RobotAction(
        primitive_action=prim,
        subject_object_id=subj,
        target_joint_positions=(0.05, 0.1, 0.0, -1.50, 0.0, 1.55, -0.785),
        target_gripper_width=0.050,
        duration_seconds=0.10,
        optional_target_pose=(0.50, -0.10, 0.15),
    )


def _make_synthetic_dataset(num_episodes: int = 10, steps_per_ep: int = 24, seed: int = 7):
    rng = np.random.default_rng(seed)
    n = num_episodes * steps_per_ep
    states_t = np.zeros((n, STATE_DIM), dtype=np.float32)
    actions_t = np.zeros((n, ACTION_DIM), dtype=np.float32)
    states_n = np.zeros((n, STATE_DIM), dtype=np.float32)
    cp_t = np.zeros((n, 4, 3), dtype=np.float32)
    cv_t = np.zeros((n, 4, 3), dtype=np.float32)
    cvis_t = np.ones((n, 4), dtype=np.float32)
    cp_n = np.zeros((n, 4, 3), dtype=np.float32)
    cv_n = np.zeros((n, 4, 3), dtype=np.float32)
    cvis_n = np.ones((n, 4), dtype=np.float32)
    ep_ids = np.zeros((n,), dtype=np.int32)
    ep_cats = []
    act_cats = []
    contacts = np.zeros((n,), dtype=bool)
    ts_t = np.zeros((n,), dtype=np.float64)
    ts_n = np.zeros((n,), dtype=np.float64)

    idx = 0
    for ep in range(num_episodes):
        cat = "pick_place" if ep % 2 == 0 else "push_contact"
        for step in range(steps_per_ep):
            ws = _make_sample_world_state(ts=step * 0.10)
            subj = CUBE_ORDER[(ep + step) % 4]
            dq = float(rng.uniform(-0.3, 0.3))
            act = RobotAction(
                primitive_action=PrimitiveAction.MOVE_TO_TARGET if step % 2 == 0 else PrimitiveAction.APPROACH_OBJECT,
                subject_object_id=subj,
                target_joint_positions=(dq, 0.0, 0.0, -1.5, 0.0, 1.5, -0.785),
                target_gripper_width=0.050,
                duration_seconds=0.10,
                optional_target_pose=(0.50, 0.0, 0.20),
            )
            sv = StateFeatureEncoder.encode(ws)
            av = ActionEncoder.encode(act)
            # Deterministic physics rule in synthetic fixture: subject cube moves proportional to dq when MOVE_TO_TARGET.
            dp = np.zeros((4, 3), dtype=np.float32)
            nv = np.zeros((4, 3), dtype=np.float32)
            subj_idx = CUBE_ORDER.index(subj)
            if act.primitive_action == PrimitiveAction.MOVE_TO_TARGET:
                dp[subj_idx, 0] = 0.04 * dq + 0.006
                dp[subj_idx, 1] = -0.02 * dq
                nv[subj_idx, 0] = dp[subj_idx, 0] / 0.10
                nv[subj_idx, 1] = dp[subj_idx, 1] / 0.10

            states_t[idx] = sv
            actions_t[idx] = av
            states_n[idx] = sv
            for ci, c in enumerate(CUBE_ORDER):
                cp_t[idx, ci] = ws.get_object(c).position_world  # type: ignore[union-attr]
                cv_t[idx, ci] = ws.get_object(c).linear_velocity  # type: ignore[union-attr]
            cp_n[idx] = cp_t[idx] + dp
            cv_n[idx] = nv
            ep_ids[idx] = ep
            ep_cats.append(cat)
            act_cats.append(act.primitive_action.value)  # type: ignore[union-attr]
            contacts[idx] = (act.primitive_action == PrimitiveAction.MOVE_TO_TARGET)
            ts_t[idx] = step * 0.10
            ts_n[idx] = (step + 1) * 0.10
            idx += 1

    arrays = {
        "state_t": states_t,
        "action_t": actions_t,
        "state_next": states_n,
        "cube_pos_t": cp_t,
        "cube_vel_t": cv_t,
        "cube_vis_t": cvis_t,
        "cube_pos_next": cp_n,
        "cube_vel_next": cv_n,
        "cube_vis_next": cvis_n,
        "episode_ids": ep_ids,
        "episode_categories": np.asarray(ep_cats),
        "action_categories": np.asarray(act_cats),
        "contact_flags": contacts,
        "timestamps_t": ts_t,
        "timestamps_next": ts_n,
    }
    return prepare_episode_splits(
        arrays,
        metadata={"horizon_s": 0.10, "steps_per_horizon": 50, "sample_stride_steps": 50},
    )


# --- A. Schemas ---


def test_world_object_state_creation_and_json_roundtrip() -> None:
    obj = WorldObjectState("cube_red", (0.44, -0.20, 0.025), (0.01, -0.02, 0.0), True, "cube")
    restored = WorldObjectState.from_dict(obj.to_dict())
    assert restored == obj


def test_world_state_canonical_ordering_and_serialization() -> None:
    objs = list(reversed(_make_sample_objects()))
    ws = WorldState(
        timestamp=2.5,
        objects=objs,
        robot_joint_positions=(0.0,) * 7,
        robot_joint_velocities=(0.0,) * 7,
        end_effector_position=(0.55, 0.0, 0.62),
        end_effector_orientation=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        gripper_width=0.08,
    )
    assert tuple(o.object_id for o in ws.objects) == CUBE_ORDER
    restored = WorldState.from_dict(json.loads(ws.to_json()))
    assert restored.timestamp == pytest.approx(2.5)
    assert tuple(o.object_id for o in restored.objects) == CUBE_ORDER


def test_world_state_rejects_nan_inf_duplicate_and_bad_shapes() -> None:
    with pytest.raises(ValueError):
        WorldObjectState("cube_red", (float("nan"), 0.0, 0.025), (0.0, 0.0, 0.0), True)
    with pytest.raises(ValueError):
        WorldState(
            timestamp=0.0,
            objects=_make_sample_objects(),
            robot_joint_positions=(0.0, 0.0, 0.0),  # wrong length
            robot_joint_velocities=(0.0,) * 7,
            end_effector_position=(0.5, 0.0, 0.6),
            end_effector_orientation=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
            gripper_width=0.08,
        )
    dup = _make_sample_objects() + [_make_sample_objects()[0]]
    with pytest.raises(ValueError):
        WorldState(
            timestamp=0.0,
            objects=dup,
            robot_joint_positions=(0.0,) * 7,
            robot_joint_velocities=(0.0,) * 7,
            end_effector_position=(0.5, 0.0, 0.6),
            end_effector_orientation=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
            gripper_width=0.08,
        )


def test_world_state_visibility_mask_handles_missing_and_occluded_cubes() -> None:
    ws = _make_sample_world_state(missing_yellow=True)
    mask = ws.visibility_mask()
    assert mask.tolist() == [1.0, 1.0, 1.0, 0.0]


def test_robot_action_creation_validation_and_json_roundtrip() -> None:
    act = _make_sample_action()
    restored = RobotAction.from_dict(json.loads(act.to_json()))
    assert restored == act


def test_robot_action_rejects_invalid_duration_width_or_joints() -> None:
    with pytest.raises(ValueError):
        RobotAction(PrimitiveAction.APPROACH_OBJECT, "cube_red", (0.0,) * 7, 0.05, 0.0)
    with pytest.raises(ValueError):
        RobotAction(PrimitiveAction.APPROACH_OBJECT, "cube_red", (0.0,) * 7, 0.25, 0.10)
    with pytest.raises(ValueError):
        RobotAction(PrimitiveAction.APPROACH_OBJECT, "cube_red", (0.0,) * 6, 0.05, 0.10)


def test_predicted_world_state_and_prediction_result_serialization() -> None:
    pws = PredictedWorldState(
        predicted_timestamp=1.1,
        predicted_objects=_make_sample_objects(),
        prediction_horizon_seconds=0.10,
        ensemble_uncertainty={"mean_position_std_m": 0.001},
        warnings=[],
    )
    res = PredictionResult(
        success=True,
        predicted_state=pws,
        inference_time_ms=1.23,
        confidence_information={"ensemble_size": 3},
    )
    restored = PredictionResult.from_dict(json.loads(res.to_json()))
    assert restored.success is True
    assert restored.predicted_state is not None
    assert restored.predicted_state.predicted_timestamp == pytest.approx(1.1)


# --- B. State Encoder ---


def _dummy_robot_state(ts: float = 1.0) -> RobotState:
    return RobotState(
        joint_positions=np.array([0.0, 0.0, 0.0, -1.57, 0.0, 1.57, -0.785], dtype=np.float64),
        joint_velocities=np.zeros(7, dtype=np.float64),
        end_effector_position=np.array([0.5545, 0.0, 0.6245], dtype=np.float64),
        end_effector_orientation=np.eye(3, dtype=np.float64),
        end_effector_quaternion=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
        end_effector_velocity=np.zeros(6, dtype=np.float64),
        gripper_state=np.array([0.04, 0.04], dtype=np.float64),
        simulation_time=ts,
    )


def _dummy_scene_obs(ts: float, red_x: float = 0.44, include_blue: bool = True) -> SceneObservation:
    objs = [
        ObjectDetection("cube_red", "cube", "RED", (10, 10, 20, 20), (20.0, 20.0), (red_x, -0.20, 0.025), 400, 0.9),
        ObjectDetection("cube_green", "cube", "GREEN", (30, 10, 20, 20), (40.0, 20.0), (0.44, 0.04, 0.025), 400, 0.9),
        ObjectDetection("cube_yellow", "cube", "YELLOW", (50, 10, 20, 20), (60.0, 20.0), (0.58, 0.02, 0.025), 400, 0.9),
    ]
    if include_blue:
        objs.append(
            ObjectDetection("cube_blue", "cube", "BLUE", (70, 10, 20, 20), (80.0, 20.0), (0.56, -0.14, 0.025), 400, 0.9)
        )
    return SceneObservation(timestamp=ts, image_width=640, image_height=480, objects=objs, processing_time_ms=5.0)


def test_runtime_encoder_uses_camera_positions_and_zero_vel_on_first_frame() -> None:
    enc = RuntimeObservationEncoder()
    ws = enc.encode_world_state(_dummy_scene_obs(1.0, red_x=0.44), _dummy_robot_state(1.0))
    assert ws.observation_source == "runtime_camera"
    assert ws.observation_validity["has_previous_observation"] is False
    assert ws.get_object("cube_red").linear_velocity == (0.0, 0.0, 0.0)  # type: ignore[union-attr]
    assert ws.gripper_width == pytest.approx(0.08)


def test_runtime_encoder_estimates_velocity_from_consecutive_camera_frames() -> None:
    enc = RuntimeObservationEncoder()
    _ = enc.encode_world_state(_dummy_scene_obs(1.0, red_x=0.44), _dummy_robot_state(1.0))
    ws2 = enc.encode_world_state(_dummy_scene_obs(1.1, red_x=0.46), _dummy_robot_state(1.1))
    assert ws2.observation_validity["cube_red_velocity_estimated"] is True
    assert ws2.get_object("cube_red").linear_velocity[0] == pytest.approx(0.20, abs=1e-4)  # type: ignore[union-attr]


def test_runtime_encoder_handles_missing_objects_and_irregular_timestamps() -> None:
    enc = RuntimeObservationEncoder()
    _ = enc.encode_world_state(_dummy_scene_obs(2.0, red_x=0.44, include_blue=False), _dummy_robot_state(2.0))
    # Backward timestamp (irregular) + missing blue cube
    ws_irr = enc.encode_world_state(_dummy_scene_obs(1.9, red_x=0.45, include_blue=False), _dummy_robot_state(1.9))
    assert ws_irr.observation_validity["velocity_dt_valid"] is False
    assert ws_irr.get_object("cube_red").linear_velocity == (0.0, 0.0, 0.0)  # type: ignore[union-attr]
    assert ws_irr.get_object("cube_blue").visible is False  # type: ignore[union-attr]


def test_runtime_encoder_clips_extreme_velocity_spikes() -> None:
    enc = RuntimeObservationEncoder()
    _ = enc.encode_world_state(_dummy_scene_obs(1.0, red_x=0.20), _dummy_robot_state(1.0))
    ws2 = enc.encode_world_state(_dummy_scene_obs(1.01, red_x=0.90), _dummy_robot_state(1.01))
    speed = np.linalg.norm(ws2.get_object("cube_red").linear_velocity)  # type: ignore[union-attr]
    assert speed <= enc.config.max_estimated_speed_m_s + 1e-6


def test_offline_simulator_state_reader_extracts_exact_mujoco_states() -> None:
    runner = SimulationRunner(config=load_stage1_config(root_dir=PROJECT_ROOT))
    runner.run_headless(num_steps=30)
    reader = OfflineSimulatorStateReader(runner.model)
    ws = reader.read_world_state(runner.data)
    assert ws.observation_source == "offline_simulator"
    gt_red = runner.env.get_cube_state("cube_red")
    assert ws.get_object("cube_red").position_world == pytest.approx(tuple(gt_red.position))  # type: ignore[union-attr]


def test_state_feature_encoder_dimension_finiteness_and_normalizer() -> None:
    ws1 = _make_sample_world_state(ts=1.0, offset_x=0.0)
    ws2 = _make_sample_world_state(ts=1.1, offset_x=0.05)
    batch = StateFeatureEncoder.encode_batch([ws1, ws2])
    assert batch.shape == (2, STATE_DIM)
    assert np.isfinite(batch).all()
    norm = StateFeatureNormalizer().fit(batch)
    out = norm.transform(batch)
    assert np.allclose(out.mean(axis=0), 0.0, atol=1e-5)


# --- C. Action Encoder ---


def test_action_encoder_covers_all_nine_primitives_uniquely() -> None:
    assert len(PRIMITIVE_ACTION_ORDER) == 9
    vecs = [ActionEncoder.encode(_make_sample_action(prim=p))[:9] for p in PRIMITIVE_ACTION_ORDER]
    eye = np.stack(vecs, axis=0)
    assert np.allclose(eye, np.eye(9))


def test_action_encoder_object_identity_one_hot_and_none() -> None:
    subjs = list(CUBE_ORDER) + [None]
    mats = [ActionEncoder.encode(_make_sample_action(subj=s))[9:14] for s in subjs]
    assert np.allclose(np.stack(mats, axis=0), np.eye(5))


def test_action_encoder_continuous_joints_gripper_duration_and_optional_pose() -> None:
    act_with = _make_sample_action()
    act_without = replace(act_with, optional_target_pose=None)
    vw = ActionEncoder.encode(act_with)
    vo = ActionEncoder.encode(act_without)
    assert vw.shape == (ACTION_DIM,)
    assert vw[14 + 7] == pytest.approx(0.050)
    assert vw[14 + 8] == pytest.approx(0.10)
    assert vw[14 + 9] == pytest.approx(1.0)
    assert vo[14 + 9] == pytest.approx(0.0)
    assert np.allclose(vo[14 + 10 : 14 + 13], 0.0)


def test_action_feature_normalizer_fit_and_transform_roundtrip() -> None:
    b = ActionFeatureEncoderBatch = ActionEncoder.encode_batch(
        [_make_sample_action(PrimitiveAction.APPROACH_OBJECT), _make_sample_action(PrimitiveAction.RETREAT)]
    )
    norm = ActionFeatureNormalizer().fit(b)
    restored = ActionFeatureNormalizer.from_dict(norm.to_dict())
    assert np.allclose(norm.transform(b), restored.transform(b))


# --- D. Dataset & Data Collection ---


def test_mini_mujoco_data_collection_generates_real_valid_transitions(tmp_path: Path) -> None:
    cfg = DataCollectionConfig(
        seed=99,
        num_pick_place_episodes=1,
        num_multi_object_episodes=0,
        num_push_contact_episodes=1,
        num_free_and_release_episodes=1,
    )
    meta = collect_world_model_dataset(config=cfg, output_dir=tmp_path)
    assert meta["num_episodes"] == 3
    assert meta["total_transitions"] > 20
    assert Path(meta["dataset_path"]).is_file()


def test_dataset_validation_rejects_nan_inf_or_bad_shapes() -> None:
    ds = _make_synthetic_dataset(num_episodes=5, steps_per_ep=6)
    bad = {
        "state_t": ds.train.state_t.copy(),
        "action_t": ds.train.action_t.copy(),
        "state_next": ds.train.state_next.copy(),
        "cube_pos_t": ds.train.cube_pos_t.copy(),
        "cube_vel_t": ds.train.cube_vel_t.copy(),
        "cube_vis_t": ds.train.cube_vis_t.copy(),
        "cube_pos_next": ds.train.cube_pos_next.copy(),
        "cube_vel_next": ds.train.cube_vel_next.copy(),
        "cube_vis_next": ds.train.cube_vis_next.copy(),
        "episode_ids": ds.train.episode_ids.copy(),
        "action_categories": ds.train.action_categories.copy(),
    }
    bad["state_t"][0, 0] = np.nan
    with pytest.raises(ValueError):
        validate_transition_arrays(bad)


def test_episode_level_split_has_zero_episode_leakage() -> None:
    ds = _make_synthetic_dataset(num_episodes=12, steps_per_ep=10)
    tr_eps = set(ds.train.unique_episodes)
    va_eps = set(ds.val.unique_episodes)
    te_eps = set(ds.test.unique_episodes)
    assert tr_eps and va_eps and te_eps
    assert tr_eps.isdisjoint(va_eps)
    assert tr_eps.isdisjoint(te_eps)
    assert va_eps.isdisjoint(te_eps)


def test_episode_split_approximate_ratios_and_normalizer_fit_on_train_only() -> None:
    ds = _make_synthetic_dataset(num_episodes=20, steps_per_ep=10)
    total = ds.train.num_transitions + ds.val.num_transitions + ds.test.num_transitions
    assert ds.train.num_transitions / total >= 0.60
    assert np.allclose(ds.state_normalizer.mean, ds.train.state_t.mean(axis=0), atol=1e-5)


def test_transition_split_masked_targets_exclude_occluded_objects() -> None:
    ds = _make_synthetic_dataset(num_episodes=6, steps_per_ep=4)
    assert ds.train.valid_mask.shape == (ds.train.num_transitions, 4)


def test_split_manifest_serialization_roundtrip(tmp_path: Path) -> None:
    ds = _make_synthetic_dataset(num_episodes=6, steps_per_ep=4)
    manifest = ds.save_split_manifest(tmp_path / "manifest.json")
    loaded = json.loads(manifest.read_text(encoding="utf-8"))
    assert loaded["train_episodes"] == ds.train.unique_episodes
    assert loaded["test_episodes"] == ds.test.unique_episodes


# --- E. Model ---


def test_dynamics_mlp_forward_pass_output_dimensions_and_finiteness() -> None:
    cfg = DynamicsModelConfig(hidden_dims=(64, 64))
    net = ActionConditionedDynamicsMLP(cfg)
    s = torch.randn(8, STATE_DIM)
    a = torch.randn(8, ACTION_DIM)
    dp, nv = net(s, a)
    assert dp.shape == (8, 4, 3)
    assert nv.shape == (8, 4, 3)
    assert torch.isfinite(dp).all() and torch.isfinite(nv).all()


def test_dynamics_mlp_batch_inference_and_cpu_execution() -> None:
    net = ActionConditionedDynamicsMLP(DynamicsModelConfig(hidden_dims=(32, 32))).to("cpu")
    dp, nv = net(torch.zeros(3, STATE_DIM), torch.zeros(3, ACTION_DIM))
    assert dp.device.type == "cpu"
    assert nv.shape == (3, 4, 3)


def test_dynamics_mlp_cuda_execution_if_available() -> None:
    dev = select_torch_device("auto")
    if not torch.cuda.is_available():
        assert dev.type == "cpu"
        pytest.skip("CUDA unavailable on this runner")
    assert dev.type == "cuda"
    net = ActionConditionedDynamicsMLP(DynamicsModelConfig(hidden_dims=(64, 64))).to(dev)
    dp, nv = net(torch.randn(4, STATE_DIM, device=dev), torch.randn(4, ACTION_DIM, device=dev))
    assert dp.device.type == "cuda" and torch.isfinite(dp).all() and torch.isfinite(nv).all()


def test_masked_dynamics_loss_ignores_invisible_object_slots() -> None:
    cfg = DynamicsModelConfig()
    pred_dp = torch.zeros(2, 4, 3)
    pred_nv = torch.zeros(2, 4, 3)
    tgt_dp = torch.zeros(2, 4, 3)
    tgt_nv = torch.zeros(2, 4, 3)
    tgt_dp[:, 3, :] = 100.0  # Huge error on slot 3, which is masked out
    mask = torch.tensor([[1.0, 1.0, 1.0, 0.0], [1.0, 1.0, 1.0, 0.0]])
    loss, pos_l, vel_l = masked_dynamics_loss(pred_dp, pred_nv, tgt_dp, tgt_nv, mask, cfg)
    assert loss.item() == pytest.approx(0.0)
    assert pos_l.item() == pytest.approx(0.0) and vel_l.item() == pytest.approx(0.0)


# --- F. Training ---


def test_training_loss_decreases_on_deterministic_synthetic_dataset() -> None:
    ds = _make_synthetic_dataset(num_episodes=10, steps_per_ep=24)
    m_cfg = DynamicsModelConfig(hidden_dims=(64, 64))
    t_cfg = TrainingConfig(epochs=25, batch_size=32, learning_rate=2e-3, early_stopping_patience=15, device="cpu")
    _, hist = train_single_member(ds, m_cfg, t_cfg, seed=11, torch_device=torch.device("cpu"))
    assert hist["train_loss_curve"][-1] < hist["train_loss_curve"][0] * 0.5


def test_checkpoint_save_and_load_preserves_exact_predictions(tmp_path: Path) -> None:
    ds = _make_synthetic_dataset(num_episodes=8, steps_per_ep=16)
    m_cfg = DynamicsModelConfig(hidden_dims=(32, 32))
    t_cfg = TrainingConfig(epochs=6, batch_size=32, ensemble_seeds=(1, 2, 3), device="cpu")
    ens, _ = train_world_model_ensemble(ds, m_cfg, t_cfg, checkpoint_dir=tmp_path)
    out_before = ens.predict_batch(ds.test.state_t[:4], ds.test.action_t[:4])

    loaded = WorldModelEnsemble.load(tmp_path, device="cpu")
    out_after = loaded.predict_batch(ds.test.state_t[:4], ds.test.action_t[:4])
    assert np.allclose(out_before.mean_delta_pos, out_after.mean_delta_pos, atol=1e-6)


def test_training_reproducibility_with_same_seed() -> None:
    ds = _make_synthetic_dataset(num_episodes=8, steps_per_ep=12)
    m_cfg = DynamicsModelConfig(hidden_dims=(32, 32))
    t_cfg = TrainingConfig(epochs=8, batch_size=32, device="cpu")
    m1, h1 = train_single_member(ds, m_cfg, t_cfg, seed=77, torch_device=torch.device("cpu"))
    m2, h2 = train_single_member(ds, m_cfg, t_cfg, seed=77, torch_device=torch.device("cpu"))
    assert h1["best_val_loss"] == pytest.approx(h2["best_val_loss"], abs=1e-7)
    x_s = torch.randn(2, STATE_DIM)
    x_a = torch.randn(2, ACTION_DIM)
    assert torch.allclose(m1(x_s, x_a)[0], m2(x_s, x_a)[0])


# --- G. Ensemble ---


def test_ensemble_computes_mean_and_empirical_variance_across_three_models() -> None:
    ds = _make_synthetic_dataset(num_episodes=6, steps_per_ep=10)
    m_cfg = DynamicsModelConfig(hidden_dims=(32, 32))
    models = [ActionConditionedDynamicsMLP(m_cfg) for _ in range(3)]
    ens = WorldModelEnsemble(models, m_cfg, ds.state_normalizer, ds.action_normalizer, device="cpu")
    out = ens.predict_batch(ds.test.state_t[:3], ds.test.action_t[:3])
    assert out.member_delta_pos.shape == (3, 3, 4, 3)
    assert np.allclose(out.mean_delta_pos, out.member_delta_pos.mean(axis=0))
    assert np.allclose(out.pos_var, out.member_delta_pos.var(axis=0))


def test_ensemble_flags_high_disagreement_predictions() -> None:
    ds = _make_synthetic_dataset(num_episodes=6, steps_per_ep=6)
    m_cfg = DynamicsModelConfig(hidden_dims=(32, 32))
    models = [ActionConditionedDynamicsMLP(m_cfg) for _ in range(3)]
    # Make thresholds very tiny so random untrained members immediately trigger high disagreement flag.
    ens = WorldModelEnsemble(
        models, m_cfg, ds.state_normalizer, ds.action_normalizer, device="cpu", high_pos_std_threshold_m=1e-6
    )
    out = ens.predict_batch(ds.test.state_t[:1], ds.test.action_t[:1])
    assert out.high_uncertainty_mask.any()
    assert len(out.high_uncertainty_objects[0]) >= 1


def test_ensemble_masks_invisible_objects_in_mean_and_variance() -> None:
    ds = _make_synthetic_dataset(num_episodes=6, steps_per_ep=6)
    m_cfg = DynamicsModelConfig(hidden_dims=(32, 32))
    ens = WorldModelEnsemble([ActionConditionedDynamicsMLP(m_cfg) for _ in range(3)], m_cfg, ds.state_normalizer, ds.action_normalizer, device="cpu")
    vis = np.array([[1.0, 1.0, 1.0, 0.0]], dtype=np.float32)
    out = ens.predict_batch(ds.test.state_t[:1], ds.test.action_t[:1], visibility_masks=vis)
    assert np.allclose(out.mean_delta_pos[0, 3], 0.0)
    assert out.pos_std_per_object[0, 3] == pytest.approx(0.0)


# --- H. Evaluation & Baselines ---


def test_persistence_and_constant_velocity_baseline_predictions() -> None:
    pos = np.ones((2, 4, 3), dtype=np.float32)
    vel = np.full((2, 4, 3), 0.5, dtype=np.float32)
    dp_p, _ = PersistenceBaseline().predict(pos, vel, horizon_s=0.10)
    dp_cv, nv_cv = ConstantVelocityBaseline().predict(pos, vel, horizon_s=0.10)
    assert np.allclose(dp_p, 0.0)
    assert np.allclose(dp_cv, 0.05)
    assert np.allclose(nv_cv, 0.5)


def test_evaluation_metrics_and_multistep_rollout_report_structure(tmp_path: Path) -> None:
    ds = _make_synthetic_dataset(num_episodes=8, steps_per_ep=16)
    m_cfg = DynamicsModelConfig(hidden_dims=(48, 48))
    t_cfg = TrainingConfig(epochs=10, batch_size=32, ensemble_seeds=(1, 2, 3), device="cpu")
    ens, _ = train_world_model_ensemble(ds, m_cfg, t_cfg, checkpoint_dir=tmp_path)
    report = evaluate_world_model(ens, ds, output_report_path=tmp_path / "eval.json")
    assert (tmp_path / "eval.json").is_file()
    for key in ("world_model", "persistence_baseline", "constant_velocity_baseline", "multi_step_rollouts", "uncertainty_evaluation", "inference_latency"):
        assert key in report
    assert set(report["multi_step_rollouts"].keys()) == {"0.10s", "0.20s", "0.50s"}


def test_trained_model_beats_persistence_on_deterministic_action_dataset(tmp_path: Path) -> None:
    ds = _make_synthetic_dataset(num_episodes=12, steps_per_ep=24)
    m_cfg = DynamicsModelConfig(hidden_dims=(64, 64))
    t_cfg = TrainingConfig(epochs=35, batch_size=32, learning_rate=2e-3, ensemble_seeds=(5, 6, 7), device="cpu")
    ens, _ = train_world_model_ensemble(ds, m_cfg, t_cfg, checkpoint_dir=tmp_path)
    report = evaluate_world_model(ens, ds)
    assert report["baseline_comparison"]["beats_persistence"] is True
    assert report["baseline_comparison"]["beats_constant_velocity"] is True


# --- I. Predictor, Adapter & Visualization ---


def test_runtime_predictor_accepts_scene_obs_and_rejects_invalid_inputs() -> None:
    ds = _make_synthetic_dataset(num_episodes=6, steps_per_ep=8)
    m_cfg = DynamicsModelConfig(hidden_dims=(32, 32))
    ens = WorldModelEnsemble([ActionConditionedDynamicsMLP(m_cfg) for _ in range(3)], m_cfg, ds.state_normalizer, ds.action_normalizer, device="cpu")
    predictor = WorldModelPredictor(ens, trained_horizon_s=0.10)

    ws = RuntimeObservationEncoder().encode_world_state(_dummy_scene_obs(1.0), _dummy_robot_state(1.0))
    res = predictor.predict(ws, _make_sample_action(), prediction_horizon=0.10)
    assert res.success is True
    assert res.predicted_state is not None
    assert res.confidence_information["observation_source"] == "runtime_camera"

    bad = predictor.predict(ws, _make_sample_action(), prediction_horizon=-0.1)
    assert bad.success is False and bad.errors


def test_predictor_multistep_rollout_accumulates_uncertainty() -> None:
    runner = SimulationRunner(config=load_stage1_config(root_dir=PROJECT_ROOT))
    runner.run_headless(num_steps=20)
    ds = _make_synthetic_dataset(num_episodes=6, steps_per_ep=8)
    m_cfg = DynamicsModelConfig(hidden_dims=(32, 32))
    ens = WorldModelEnsemble([ActionConditionedDynamicsMLP(m_cfg) for _ in range(3)], m_cfg, ds.state_normalizer, ds.action_normalizer, device="cpu")
    predictor = WorldModelPredictor(ens, robot_model=runner.model, trained_horizon_s=0.10)

    ws = _make_sample_world_state(ts=0.0)
    actions = [_make_sample_action() for _ in range(5)]
    rollout = predictor.rollout(ws, actions)
    assert len(rollout) == 5
    step1_unc = rollout[0].predicted_state.ensemble_uncertainty["cumulative_position_std_m"]["cube_red"]
    step5_unc = rollout[4].predicted_state.ensemble_uncertainty["cumulative_position_std_m"]["cube_red"]
    assert step5_unc >= step1_unc


def test_planning_adapter_converts_stage4_task_and_evaluates_without_moving_robot() -> None:
    runner = SimulationRunner(config=load_stage1_config(root_dir=PROJECT_ROOT))
    runner.run_headless(num_steps=40)
    q_before = runner.env.get_arm_qpos().copy()

    camera = MuJoCoCamera(runner.model, runner.data, camera_name="overview", width=640, height=480)
    try:
        cam_obs = camera.capture_observation()
        scene_obs = SceneUnderstanding(config_path=PROJECT_ROOT / "configs" / "perception_config.json").detect_scene(
            cam_obs.rgb, cam_obs.depth, cam_obs.camera_params, cam_obs.timestamp
        )
        rstate = read_robot_state(runner.model, runner.data)
        ws = RuntimeObservationEncoder().encode_world_state(scene_obs, rstate)
        cmd = CommandService(config_path=PROJECT_ROOT / "configs" / "language_config.json")
        plan = create_plan(
            cmd.process_instruction("Move the red cube to the left", scene_observation=scene_obs),
            scene_obs,
            RobotPlanningState(tuple(float(v) for v in rstate.end_effector_position), camera_params=cam_obs.camera_params),  # type: ignore[arg-type]
            PlanningConfig.from_json(PROJECT_ROOT / "configs" / "planning_config.json"),
        )
        ds = _make_synthetic_dataset(num_episodes=6, steps_per_ep=8)
        m_cfg = DynamicsModelConfig(hidden_dims=(32, 32))
        ens = WorldModelEnsemble([ActionConditionedDynamicsMLP(m_cfg) for _ in range(3)], m_cfg, ds.state_normalizer, ds.action_normalizer, device="cpu")
        predictor = WorldModelPredictor(ens, robot_model=runner.model)
        adapter = PlanningWorldModelAdapter(predictor, runner.model)
        cand = adapter.evaluate_task_candidate(ws, plan, task_index=0)
        assert cand.num_rollout_steps >= 10
        # Robot must NOT move during planning rollout preview!
        assert np.allclose(runner.env.get_arm_qpos(), q_before)
    finally:
        camera.close()


def test_prediction_visualization_renders_and_saves_png(tmp_path: Path) -> None:
    rgb = np.zeros((480, 640, 3), dtype=np.uint8)
    rot = np.array(
        [[0.6549077, -0.31523616, 0.68682026], [0.75570888, 0.27318799, -0.59520788], [0.0, 0.90884239, 0.41713968]]
    )
    pos = np.array([1.70, -1.15, 1.12])
    cam_params = CameraParameters(
        camera_name="overview",
        camera_id=0,
        width=640,
        height=480,
        fovy_deg=45.0,
        fx=500.0,
        fy=500.0,
        cx=320.0,
        cy=240.0,
        intrinsic_matrix=np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]]),
        camera_position_world=pos,
        camera_rotation_world=rot,
        extrinsic_cam_to_world=np.eye(4),
        z_near=0.05,
        z_far=15.0,
    )
    ws = _make_sample_world_state(ts=1.0)
    pred = PredictedWorldState(
        predicted_timestamp=1.1,
        predicted_objects=_make_sample_objects(offset_x=0.04),
        prediction_horizon_seconds=0.10,
        ensemble_uncertainty={"per_object": {c: {"position_std_m": 0.002} for c in CUBE_ORDER}},
    )
    out = save_prediction_comparison_image(tmp_path / "preview.png", rgb, cam_params, ws, pred, actual_future_state=ws)
    assert out.is_file() and out.stat().st_size > 1000
