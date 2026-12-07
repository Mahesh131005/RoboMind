"""Baseline models, held-out test metrics, and multi-step rollout evaluation."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from configs import PathConfig
from planning.schemas import PrimitiveAction
from simulation import load_stage1_config
from world_model.action_encoder import PRIMITIVE_ACTION_ORDER
from world_model.dataset import PreparedWorldModelDataset, TransitionSplit
from world_model.ensemble import WorldModelEnsemble
from world_model.predictor import WorldModelPredictor
from world_model.schemas import CUBE_ORDER, RobotAction, WorldObjectState, WorldState


class PersistenceBaseline:
    """Zero-displacement baseline predicting objects stay at their current positions."""

    name: str = "persistence_baseline"

    def predict(self, cube_pos_t: np.ndarray, cube_vel_t: np.ndarray, horizon_s: float) -> tuple[np.ndarray, np.ndarray]:
        pred_delta_pos = np.zeros_like(cube_pos_t, dtype=np.float32)
        pred_next_vel = np.zeros_like(cube_vel_t, dtype=np.float32)
        return pred_delta_pos, pred_next_vel


class ConstantVelocityBaseline:
    """Kinematic baseline extrapolating ``delta_pos = v_t * horizon_s``."""

    name: str = "constant_velocity_baseline"

    def predict(self, cube_pos_t: np.ndarray, cube_vel_t: np.ndarray, horizon_s: float) -> tuple[np.ndarray, np.ndarray]:
        pred_delta_pos = (cube_vel_t * float(horizon_s)).astype(np.float32)
        pred_next_vel = cube_vel_t.astype(np.float32)
        return pred_delta_pos, pred_next_vel


def _compute_regression_metrics(
    pred_delta_pos: np.ndarray,
    pred_next_vel: np.ndarray,
    true_delta_pos: np.ndarray,
    true_next_vel: np.ndarray,
    mask: np.ndarray,
) -> dict[str, Any]:
    """Compute masked MAE, RMSE, Euclidean position error, and per-cube breakdowns."""
    m3 = mask[:, :, None] > 0.5  # (N, 4, 1)
    denom = max(1, int(mask.sum()) * 3)

    pos_err = np.abs(pred_delta_pos - true_delta_pos) * m3
    pos_sq = ((pred_delta_pos - true_delta_pos) ** 2) * m3
    vel_err = np.abs(pred_next_vel - true_next_vel) * m3
    vel_sq = ((pred_next_vel - true_next_vel) ** 2) * m3

    l2_per_slot = np.linalg.norm(pred_delta_pos - true_delta_pos, axis=-1) * mask
    mean_l2_m = float(l2_per_slot.sum() / max(1.0, float(mask.sum())))

    per_cube_mae: dict[str, float] = {}
    for i, cid in enumerate(CUBE_ORDER):
        slot_m = mask[:, i]
        slot_denom = max(1, int(slot_m.sum()) * 3)
        per_cube_mae[cid] = float((np.abs(pred_delta_pos[:, i] - true_delta_pos[:, i]) * slot_m[:, None]).sum() / slot_denom)

    return {
        "position_mae_m": float(pos_err.sum() / denom),
        "position_rmse_m": float(np.sqrt(pos_sq.sum() / denom)),
        "euclidean_position_error_m": mean_l2_m,
        "velocity_mae_m_s": float(vel_err.sum() / denom),
        "velocity_rmse_m_s": float(np.sqrt(vel_sq.sum() / denom)),
        "per_cube_position_mae_m": per_cube_mae,
        "num_valid_object_steps": int(mask.sum()),
    }


def _reconstruct_world_state_and_action(split: TransitionSplit, idx: int) -> tuple[WorldState, RobotAction]:
    """Reconstruct typed ``WorldState`` and ``RobotAction`` from saved split arrays for evaluation."""
    sv = split.state_t[idx]
    av = split.action_t[idx]
    qpos = tuple(float(v) for v in sv[0:7])
    qvel = tuple(float(v) for v in sv[7:14])
    ee_pos = tuple(float(v) for v in sv[14:17])
    ee_rot_mat = sv[17:26].reshape(3, 3)
    ee_rot = tuple(tuple(float(ee_rot_mat[r, c]) for c in range(3)) for r in range(3))
    gw = float(sv[26])

    objs: list[WorldObjectState] = []
    for i, cid in enumerate(CUBE_ORDER):
        objs.append(
            WorldObjectState(
                object_id=cid,
                position_world=tuple(float(v) for v in split.cube_pos_t[idx, i]),  # type: ignore[arg-type]
                linear_velocity=tuple(float(v) for v in split.cube_vel_t[idx, i]),  # type: ignore[arg-type]
                visible=bool(split.cube_vis_t[idx, i] > 0.5),
                object_type="cube",
            )
        )

    ws = WorldState(
        timestamp=float(split.timestamps_t[idx]),
        objects=objs,
        robot_joint_positions=qpos,
        robot_joint_velocities=qvel,
        end_effector_position=ee_pos,  # type: ignore[arg-type]
        end_effector_orientation=ee_rot,  # type: ignore[arg-type]
        gripper_width=gw,
        observation_source="offline_simulator",
    )

    n_prim = len(PRIMITIVE_ACTION_ORDER)
    prim_idx = int(np.argmax(av[:n_prim]))
    subj_offset = n_prim
    subj_order = CUBE_ORDER + ("none",)
    subj_idx = int(np.argmax(av[subj_offset : subj_offset + len(subj_order)]))
    subj_val = subj_order[subj_idx]
    cont_offset = subj_offset + len(subj_order)

    has_tp = bool(av[cont_offset + 9] > 0.5)
    tp = (
        tuple(float(v) for v in av[cont_offset + 10 : cont_offset + 13])
        if has_tp
        else None
    )
    act = RobotAction(
        primitive_action=PRIMITIVE_ACTION_ORDER[prim_idx],
        subject_object_id=None if subj_val == "none" else subj_val,
        target_joint_positions=tuple(float(v) for v in av[cont_offset : cont_offset + 7]),
        target_gripper_width=float(av[cont_offset + 7]),
        duration_seconds=max(1e-3, float(av[cont_offset + 8])),
        optional_target_pose=tp,  # type: ignore[arg-type]
    )
    return ws, act


def _pct_improvement(baseline_val: float, model_val: float) -> float:
    if baseline_val <= 1e-12:
        return 0.0
    return float((baseline_val - model_val) / baseline_val * 100.0)


def evaluate_multistep_rollouts(
    predictor: WorldModelPredictor,
    split: TransitionSplit,
    step_horizon_s: float = 0.10,
    horizons_s: tuple[float, ...] = (0.10, 0.20, 0.50),
    sample_stride_steps: int = 25,
    steps_per_horizon: int = 50,
    max_rollouts_per_horizon: int = 200,
) -> dict[str, Any]:
    """Evaluate closed-loop multi-step rollouts on held-out contiguous test-episode sub-sequences."""
    # Note: Transitions in dataset were recorded at stride_steps (e.g. 25 steps = 0.05 s),
    # while each model step predicts `steps_per_horizon` (50 steps = 0.10 s).
    # Therefore consecutive non-overlapping 0.10 s steps inside an episode are spaced by index_step = steps_per_horizon // stride_steps.
    index_step = max(1, int(round(steps_per_horizon / max(1, sample_stride_steps))))

    by_ep: dict[int, list[int]] = {}
    for row_idx, eid in enumerate(split.episode_ids):
        by_ep.setdefault(int(eid), []).append(row_idx)

    persist = PersistenceBaseline()
    const_vel = ConstantVelocityBaseline()
    horizon_results: dict[str, Any] = {}

    for h_s in horizons_s:
        k_steps = max(1, int(round(h_s / step_horizon_s)))
        wm_errs: list[float] = []
        pers_errs: list[float] = []
        cv_errs: list[float] = []
        wm_stds: list[float] = []

        candidates: list[tuple[int, int]] = []
        for eid, rows in sorted(by_ep.items()):
            max_start = len(rows) - (k_steps - 1) * index_step
            for pos in range(0, max_start, index_step):
                candidates.append((eid, pos))
        candidates = candidates[:max_rollouts_per_horizon]

        for eid, start_pos in candidates:
            rows = by_ep[eid]
            step_indices = [rows[start_pos + s * index_step] for s in range(k_steps)]
            # Verify contiguous physical timestamps (avoid crossing flushed segment gaps)
            ts_ok = True
            for s in range(k_steps - 1):
                dt_gap = split.timestamps_t[step_indices[s + 1]] - split.timestamps_next[step_indices[s]]
                if abs(dt_gap) > 0.02:
                    ts_ok = False
                    break
            if not ts_ok:
                continue

            init_ws, _ = _reconstruct_world_state_and_action(split, step_indices[0])
            actions = [_reconstruct_world_state_and_action(split, ridx)[1] for ridx in step_indices]

            rollout_res = predictor.rollout(init_ws, actions, step_horizon_s=step_horizon_s)
            if len(rollout_res) != k_steps or not rollout_res[-1].success or rollout_res[-1].predicted_state is None:
                continue

            final_pred_state = rollout_res[-1].predicted_state
            pred_map = final_pred_state.object_map()
            pred_pos = np.array([pred_map[c].position_world for c in CUBE_ORDER], dtype=np.float32)

            true_init_pos = split.cube_pos_t[step_indices[0]]
            true_init_vel = split.cube_vel_t[step_indices[0]]
            true_final_pos = split.cube_pos_next[step_indices[-1]]
            vis = split.cube_vis_next[step_indices[-1]]
            valid_slots = vis > 0.5
            if not np.any(valid_slots):
                continue

            # Baseline cumulative rollout from initial state
            dp_p, _ = persist.predict(true_init_pos, true_init_vel, h_s)
            dp_cv, _ = const_vel.predict(true_init_pos, true_init_vel, h_s)
            pers_final = true_init_pos + dp_p
            cv_final = true_init_pos + dp_cv

            wm_errs.append(float(np.abs(pred_pos[valid_slots] - true_final_pos[valid_slots]).mean()))
            pers_errs.append(float(np.abs(pers_final[valid_slots] - true_final_pos[valid_slots]).mean()))
            cv_errs.append(float(np.abs(cv_final[valid_slots] - true_final_pos[valid_slots]).mean()))
            cum_stds = final_pred_state.ensemble_uncertainty.get("cumulative_position_std_m", {})
            if cum_stds:
                wm_stds.append(float(np.mean(list(cum_stds.values()))))

        wm_mae = float(np.mean(wm_errs)) if wm_errs else 0.0
        pers_mae = float(np.mean(pers_errs)) if pers_errs else 0.0
        cv_mae = float(np.mean(cv_errs)) if cv_errs else 0.0
        horizon_results[f"{h_s:.2f}s"] = {
            "num_rollouts": len(wm_errs),
            "steps": k_steps,
            "world_model_mae_m": wm_mae,
            "persistence_mae_m": pers_mae,
            "constant_velocity_mae_m": cv_mae,
            "improvement_vs_persistence_pct": _pct_improvement(pers_mae, wm_mae),
            "improvement_vs_constant_velocity_pct": _pct_improvement(cv_mae, wm_mae),
            "mean_cumulative_uncertainty_std_m": float(np.mean(wm_stds)) if wm_stds else 0.0,
        }

    return horizon_results


def evaluate_world_model(
    ensemble: WorldModelEnsemble,
    dataset: PreparedWorldModelDataset,
    robot_model: mujoco.MjModel | None = None,
    output_report_path: Path | str | None = None,
) -> dict[str, Any]:
    """Run complete held-out evaluation vs persistence and constant-velocity baselines."""
    test = dataset.test
    meta = dataset.metadata
    horizon_s = float(meta.get("horizon_s", 0.10))
    steps_h = int(meta.get("steps_per_horizon", 50))
    stride = int(meta.get("sample_stride_steps", 25))

    # Latency benchmark (batch + single sample)
    t_b0 = time.perf_counter()
    ens_pred = ensemble.predict_batch(test.state_t, test.action_t, visibility_masks=test.valid_mask)
    batch_ms = (time.perf_counter() - t_b0) * 1000.0

    latencies: list[float] = []
    for idx in range(min(50, test.num_transitions)):
        t_s0 = time.perf_counter()
        _ = ensemble.predict_batch(test.state_t[idx : idx + 1], test.action_t[idx : idx + 1], visibility_masks=test.valid_mask[idx : idx + 1])
        latencies.append((time.perf_counter() - t_s0) * 1000.0)

    persist = PersistenceBaseline()
    const_vel = ConstantVelocityBaseline()
    p_dp, p_nv = persist.predict(test.cube_pos_t, test.cube_vel_t, horizon_s)
    cv_dp, cv_nv = const_vel.predict(test.cube_pos_t, test.cube_vel_t, horizon_s)

    true_dp = test.target_delta_pos
    true_nv = test.target_next_vel
    mask = test.valid_mask

    wm_metrics = _compute_regression_metrics(ens_pred.mean_delta_pos, ens_pred.mean_next_vel, true_dp, true_nv, mask)
    pers_metrics = _compute_regression_metrics(p_dp, p_nv, true_dp, true_nv, mask)
    cv_metrics = _compute_regression_metrics(cv_dp, cv_nv, true_dp, true_nv, mask)

    # Subset analysis: active/moving transitions where any cube moved > 1mm vs contact transitions vs per-action
    disp_norm = np.linalg.norm(true_dp, axis=-1) * mask
    moving_rows = np.max(disp_norm, axis=-1) > 0.001
    contact_rows = test.contact_flags.astype(bool)

    subsets: dict[str, Any] = {}
    for label, row_mask in (("moving_transitions", moving_rows), ("contact_transitions", contact_rows)):
        if int(row_mask.sum()) == 0:
            continue
        sub_wm = _compute_regression_metrics(
            ens_pred.mean_delta_pos[row_mask],
            ens_pred.mean_next_vel[row_mask],
            true_dp[row_mask],
            true_nv[row_mask],
            mask[row_mask],
        )
        sub_pers = _compute_regression_metrics(
            p_dp[row_mask], p_nv[row_mask], true_dp[row_mask], true_nv[row_mask], mask[row_mask]
        )
        sub_cv = _compute_regression_metrics(
            cv_dp[row_mask], cv_nv[row_mask], true_dp[row_mask], true_nv[row_mask], mask[row_mask]
        )
        subsets[label] = {
            "count": int(row_mask.sum()),
            "world_model_mae_m": sub_wm["position_mae_m"],
            "persistence_mae_m": sub_pers["position_mae_m"],
            "constant_velocity_mae_m": sub_cv["position_mae_m"],
            "improvement_vs_persistence_pct": _pct_improvement(sub_pers["position_mae_m"], sub_wm["position_mae_m"]),
            "improvement_vs_constant_velocity_pct": _pct_improvement(sub_cv["position_mae_m"], sub_wm["position_mae_m"]),
        }

    per_action: dict[str, Any] = {}
    for ac in sorted({str(a) for a in test.action_categories}):
        ac_mask = test.action_categories == ac
        sub_wm = _compute_regression_metrics(
            ens_pred.mean_delta_pos[ac_mask], ens_pred.mean_next_vel[ac_mask], true_dp[ac_mask], true_nv[ac_mask], mask[ac_mask]
        )
        sub_pers = _compute_regression_metrics(
            p_dp[ac_mask], p_nv[ac_mask], true_dp[ac_mask], true_nv[ac_mask], mask[ac_mask]
        )
        sub_cv = _compute_regression_metrics(
            cv_dp[ac_mask], cv_nv[ac_mask], true_dp[ac_mask], true_nv[ac_mask], mask[ac_mask]
        )
        per_action[ac] = {
            "count": int(ac_mask.sum()),
            "world_model_mae_m": sub_wm["position_mae_m"],
            "persistence_mae_m": sub_pers["position_mae_m"],
            "constant_velocity_mae_m": sub_cv["position_mae_m"],
            "uncertainty_std_m": float(ens_pred.pos_std_per_object[ac_mask].mean()),
        }

    # Rollout evaluation
    if robot_model is None:
        sim_cfg = load_stage1_config(root_dir=PathConfig().root_dir)
        scene_xml = sim_cfg.paths.resolve_asset(sim_cfg.simulation.scene_model)
        robot_model = mujoco.MjModel.from_xml_path(str(scene_xml))
    predictor = WorldModelPredictor(ensemble=ensemble, robot_model=robot_model, trained_horizon_s=horizon_s)
    rollouts = evaluate_multistep_rollouts(
        predictor=predictor,
        split=test,
        step_horizon_s=horizon_s,
        horizons_s=(0.10, 0.20, 0.50),
        sample_stride_steps=stride,
        steps_per_horizon=steps_h,
    )

    uncertainty_summary = {
        "overall_mean_pos_std_m": float(ens_pred.pos_std_per_object.mean()),
        "moving_mean_pos_std_m": float(ens_pred.pos_std_per_object[moving_rows].mean()) if moving_rows.any() else 0.0,
        "static_mean_pos_std_m": float(ens_pred.pos_std_per_object[~moving_rows].mean()) if (~moving_rows).any() else 0.0,
        "high_uncertainty_fraction": float(ens_pred.high_uncertainty_mask.mean()),
        "note": "Empirical ensemble disagreement indicator across 3 independently initialized models.",
    }

    report: dict[str, Any] = {
        "device_used": str(ensemble.device),
        "test_transitions": test.num_transitions,
        "test_episodes": test.unique_episodes,
        "one_step_horizon_s": horizon_s,
        "world_model": wm_metrics,
        "persistence_baseline": pers_metrics,
        "constant_velocity_baseline": cv_metrics,
        "baseline_comparison": {
            "mae_improvement_vs_persistence_pct": _pct_improvement(pers_metrics["position_mae_m"], wm_metrics["position_mae_m"]),
            "mae_improvement_vs_constant_velocity_pct": _pct_improvement(cv_metrics["position_mae_m"], wm_metrics["position_mae_m"]),
            "rmse_improvement_vs_persistence_pct": _pct_improvement(pers_metrics["position_rmse_m"], wm_metrics["position_rmse_m"]),
            "rmse_improvement_vs_constant_velocity_pct": _pct_improvement(cv_metrics["position_rmse_m"], wm_metrics["position_rmse_m"]),
            "beats_persistence": bool(wm_metrics["position_mae_m"] < pers_metrics["position_mae_m"]),
            "beats_constant_velocity": bool(wm_metrics["position_mae_m"] < cv_metrics["position_mae_m"]),
        },
        "subsets": subsets,
        "per_action_category": per_action,
        "multi_step_rollouts": rollouts,
        "uncertainty_evaluation": uncertainty_summary,
        "inference_latency": {
            "single_step_mean_ms": float(np.mean(latencies)) if latencies else 0.0,
            "single_step_p95_ms": float(np.percentile(latencies, 95)) if latencies else 0.0,
            "full_test_batch_ms": float(batch_ms),
            "batch_size": test.num_transitions,
        },
    }

    if output_report_path is not None:
        out_p = Path(output_report_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return report
