# Stage 6 — Action-Conditioned Predictive World Model

## Research Objective & Scope

Stage 6 builds an **action-conditioned, object-centric predictive world model** trained directly on MuJoCo physics transitions:

$$s_{t+1} = f_\theta(s_t, a_t)$$

> [!IMPORTANT]
> **Explicit Scope:** This is a **learned state-space dynamics model** over structured object positions/velocities and robot proprioception — **not** a video-generative world model and **not** an end-to-end trained Vision-Language-Action (VLA) foundation model.

---

## Strict Runtime vs. Offline Provenance Separation

| Path | Modules | Data Source | Permitted Use |
| --- | --- | --- | --- |
| **OFFLINE** (Supervised Labels & Evaluation) | `world_model/state_encoder.py` (`OfflineSimulatorStateReader`), `world_model/data_collection.py`, `world_model/evaluation.py` | Direct MuJoCo body `qpos` / `qvel` + contacts | Supervised training targets, held-out test metrics, and post-hoc rollout evaluation |
| **RUNTIME** (Deployed Inference) | `world_model/state_encoder.py` (`RuntimeObservationEncoder`), `world_model/predictor.py`, `world_model/planning_adapter.py`, `scripts/run_world_model_demo.py` | Stage 2 RGB-D `SceneObservation` + Stage 5A `RobotState` + finite-difference camera velocities | Live single-step & multi-step future state prediction (zero access to hidden simulator object truth) |

---

## World-State & Action Representations

### WorldState (`world_model/schemas.py`, `world_model/state_encoder.py`)

- **Canonical Cube Slot Order**: `["cube_red", "cube_blue", "cube_green", "cube_yellow"]`.
- **Total Encoded `STATE_DIM` = `71`**:
  - Robot proprioception (`27`): `joint_positions (7)`, `joint_velocities (7)`, `end_effector_position (3)`, `end_effector_orientation (3×3 flattened = 9)`, `gripper_width (1)`.
  - Object-centric state (`28 = 4 × 7`): per cube `(position_world (3), linear_velocity (3), visible_mask (1))`.
  - Observation-derived EE-object relative geometry (`16 = 4 × 4`): per cube `(ee_pos - cube_pos (3), ||ee_pos - cube_pos|| (1))`, zeroed when occluded.
- **Velocity Estimation (`RuntimeObservationEncoder`)**: Computes $v = (p_t - p_{t-1}) / \Delta t$ across consecutive Stage 2 camera frames when both detections are visible and $\Delta t \in [0.005, 2.0]\text{ s}$ (clipped at $2.0\text{ m/s}$); falls back deterministically to zero velocity `(0, 0, 0)` on the initial frame, missing detections, or invalid timestamps while recording validity flags in `observation_validity`.

### RobotAction (`world_model/schemas.py`, `world_model/action_encoder.py`)

- **Total Encoded `ACTION_DIM` = `27`**:
  - `primitive_action` one-hot (`9`): `APPROACH_OBJECT`, `DESCEND_TO_GRASP`, `CLOSE_GRIPPER`, `LIFT_OBJECT`, `MOVE_TO_TARGET`, `DESCEND_TO_PLACE`, `OPEN_GRIPPER`, `RETREAT`, `VERIFY_PLACEMENT`.
  - `subject_object_id` one-hot (`5`): 4 canonical cubes + `"none"`.
  - Continuous command (`13`): `target_joint_positions (7)` rad, `target_gripper_width (1)` m, `duration_seconds (1)` s, `optional_target_pose (has_pose + x, y, z = 4)`.

---

## Dataset Generation & Episode-Level Splitting

Generated via `scripts/collect_world_model_data.py` (`artifacts/stage6/dataset/transitions.npz`) from real MuJoCo `0.002 s` physics (`prediction_horizon = 0.10 s = 50 steps`, `sample_stride = 25 steps`):

- **Total Valid Transitions**: **`13,534`** across **`50` distinct episodes** (`5,637` transitions involving physical robot-object or cube-cube contact; `seed = 202606`; collection duration `219.27 s`).
- **Episode Categories**:
  - `multi_object`: `7,266` transitions (6 multi-cube container & tabletop episodes)
  - `pick_place`: `4,207` transitions (16 Stage 5B pick-and-place episodes across table, stack, container slots)
  - `push_contact`: `1,529` transitions (20 tabletop pushing, grazing, and cube-to-cube collision episodes)
  - `free_and_release`: `532` transitions (8 free-space arm sweeps & elevated drop/settling episodes)
- **Action Category Distribution**: `MOVE_TO_TARGET` (`7,305`), `APPROACH_OBJECT` (`2,523`), `DESCEND_TO_GRASP` (`927`), `RETREAT` (`765`), `LIFT_OBJECT` (`699`), `DESCEND_TO_PLACE` (`689`), `OPEN_GRIPPER` (`356`), `CLOSE_GRIPPER` (`270`).
- **Domain Randomization & Sanity Filtering**: Temporary in-memory `MjModel` scaling of cube masses (`0.75–1.35×` default `0.08 kg`) and sliding friction (`0.75–1.25×`) on odd episodes without modifying `assets/`; unphysical constraint-pinch outliers (`|v| > 2.5 m/s` or `|Δp| > 0.25 m`) filtered at transition extraction.
- **Episode-Level Splitting (`world_model/dataset.py`)**: Stratified strictly by `episode_id` (zero cross-episode leakage) with `StateFeatureNormalizer` and `ActionFeatureNormalizer` fit exclusively on the training split:
  - **Train**: `9,690` transitions (`36` episodes)
  - **Validation**: `1,863` transitions (`7` episodes: `[6, 14, 20, 22, 36, 40, 47]`)
  - **Test (Held-Out)**: `1,981` transitions (`7` episodes: `[0, 3, 19, 24, 25, 37, 42]`)

---

## Neural Architecture, Ensemble & Training Methodology

- **PyTorch / Hardware Environment**: `torch 2.14.1+cu126` on **NVIDIA GeForce RTX 3050 6GB Laptop GPU** (with automatic CPU fallback).
- **Architecture (`ActionConditionedDynamicsMLP`)**: Object-centric shared-weights MLP (`Linear -> ReLU -> Linear -> ReLU -> Linear -> ReLU -> Linear`, hidden dims `[256, 256, 256]`, `163,847` parameters per member) applied uniformly per cube slot `i` over `[state, action, slot_onehot, is_subject, obj_state_i, ee_offset_i, min_neighbor_dist_i, nearest_neighbor_delta_i]` -> learned continuous motion gate + `(delta_pos_i (3), next_vel_i (3))`.
- **Objective & Optimization**: Visibility-masked Smooth L1 loss (`smooth_l1_beta = 0.0005`, `velocity_loss_weight = 0.20`), `AdamW` (`lr = 0.0015`, `weight_decay = 1e-6`), `ReduceLROnPlateau`, early stopping (`patience = 20`) monitored strictly on validation episodes.
- **3-Member Ensemble (`seeds = [101, 202, 303]`)**: Total training wall-clock time `49.22 s`:
  - Mean Final Training Loss: **`0.0000807`** (`8.07e-5`)
  - Mean Best Validation Loss: **`0.0003606`** (`3.61e-4`)
- **Uncertainty Quantification (`world_model/ensemble.py`)**: Outputs per-object empirical mean displacement/velocity and variance across the 3 members, flagging predictions exceeding `pos_std > 0.005 m` or `vel_std > 0.05 m/s` explicitly as an **empirical disagreement indicator (not a calibrated probability)**.

---

## Held-Out Evaluation & Baseline Comparisons (`artifacts/stage6/evaluation_report.json`)

Evaluated across all `1,981` held-out test transitions (`7,924` valid cube-steps):

### One-Step (`0.10 s`) Prediction Comparison

| Model / Baseline | Position MAE (mm) | Position RMSE (mm) | Moving MAE (mm, n=668) | Contact MAE (mm, n=783) | Velocity RMSE (m/s) |
| --- | --- | --- | --- | --- | --- |
| **World Model Ensemble** | **`0.262`** | **`1.693`** | **`0.558`** | **`0.461`** | **`0.0210`** |
| **Persistence Baseline** | `0.414` | `3.387` | `1.221` | `0.880` | `0.0356` |
| **Constant-Velocity Baseline** | `0.101` | `1.341` | `0.291` | `0.159` | `0.0225` |

- **vs. Persistence Baseline**: **`+36.64%` MAE reduction**, **`+50.01%` RMSE reduction**, **`+54.33%` improvement on moving transitions**, and **`+47.57%` improvement on contact transitions**.
- **vs. Constant-Velocity Baseline**: Because the held-out one-step test feeds exact `0.002 s` instantaneous MuJoCo velocity `v_t` directly to Constant-Velocity over a short `0.10 s` window, Constant-Velocity achieves lower 1-step MAE (`0.101 mm`) during steady smooth cruise (`MOVE_TO_TARGET`, `APPROACH_OBJECT`). However, the learned World Model **beats Constant-Velocity** on **action transition/lifting corners** (`LIFT_OBJECT`: `0.133 mm` vs `0.304 mm`, **`+56.1%`**; `DESCEND_TO_PLACE`: `0.206 mm` vs `0.329 mm`, **`+37.3%`**), overall `velocity_rmse` (`0.0210` vs `0.0225 m/s`), and **`0.50 s` closed-loop rollouts (`1.811 mm` vs `1.959 mm`, `+7.57%`)**.
- **Weakest Action Category Identified**: `CLOSE_GRIPPER` (`MAE = 1.748 mm`, `uncertainty std = 5.55 mm`, smallest sample count `48` test rows), where small cube shifts during initial finger stall exhibit higher disagreement.

### Multi-Step Closed-Loop Rollouts & Uncertainty Growth

| Rollout Horizon | Steps | Rollouts Evaluated | World Model MAE (mm) | Persistence MAE (mm) | Constant-Velocity MAE (mm) | Cumulative Uncertainty `std` (mm) |
| --- | --- | --- | --- | --- | --- | --- |
| `0.10 s` | `1` | `200` | **`0.177`** (`+68.91%` vs Pers.) | `0.571` | `0.101` | `0.273` |
| `0.20 s` | `2` | `181` | **`0.462`** (`+62.96%` vs Pers.) | `1.247` | `0.393` | `0.422` |
| `0.50 s` | `5` | `139` | **`1.811`** (`+48.61%` vs Pers., **`+7.57%` vs Const-Vel**) | `3.524` | `1.959` | `0.595` |

- **Uncertainty Discrimination**: Mean ensemble position std is **`0.987 mm`** on moving transitions vs. **`0.342 mm`** on static transitions (`2.89×` higher disagreement when cubes move).
- **Inference Latency**: CUDA single-step mean **`2.78 ms`** (`p95 = 5.17 ms`, batch `1,981` in `156.9 ms`); automatic CPU fallback supported.

---

## Known Limitations

1. **Short-Horizon 1-Step Velocity Baseline Gap**: When instantaneous noiseless `v_t` is available, `0.10 s` linear extrapolation remains tighter during uniform mid-air transport (`MOVE_TO_TARGET`), while the world model wins at grasp/lift corners (`LIFT_OBJECT`, `DESCEND_TO_PLACE`) and longer `0.50 s` rollouts.
2. **Long-Horizon (`> 5 s`) Open-Loop Drift**: Over `50+` autoregressive steps (`candidate_rollout_summary` over full pick-and-place), cumulative millimetre drift eventually separates predicted cube coordinates from the closed gripper jaw without closed-loop camera re-grounding (planned for Stage 7 MPC/re-planning).
3. **`CLOSE_GRIPPER` Variance**: Sparse `270`-row coverage yields higher uncertainty (`5.55 mm` std) on initial finger stall micro-shifts.
4. **Observation Occlusion & Static Geometry**: Assumes at most the 4 canonical tabletop cubes and fixed container/table geometry; heavily occluded cubes are masked cleanly (`visible = False`) rather than tracked through occlusion.

---

## Exact PowerShell Commands

```powershell
# 1. Install PyTorch CUDA dependencies cleanly (optional separate ML env file)
.\.venv\Scripts\python.exe -m pip install -r requirements-ml.txt

# 2. Collect MuJoCo physics transitions (saves artifacts/stage6/dataset/)
.\.venv\Scripts\python.exe scripts\collect_world_model_data.py

# 3. Train 3-member PyTorch ensemble (auto selects CUDA RTX 3050 or falls back to CPU)
.\.venv\Scripts\python.exe scripts\train_world_model.py --device auto --epochs 120 --batch-size 256

# 4. Evaluate on held-out test episodes vs Persistence and Constant-Velocity baselines
.\.venv\Scripts\python.exe scripts\evaluate_world_model.py --device auto

# 5. Run live Stage 6 runtime prediction preview demo (no physical execution)
.\.venv\Scripts\python.exe scripts\run_world_model_demo.py --instruction "Pick up the red cube and place it next to the blue cube" --compare-rollout
```
