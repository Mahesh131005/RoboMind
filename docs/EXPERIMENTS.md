# RoboMind AI — Experimental Methodology & Results (`docs/EXPERIMENTS.md`)

All quantitative figures below were measured directly in the local Windows MuJoCo 4.1.0 + PyTorch `2.14.1+cu126` (`cuda`) environment using existing saved artifacts and test logs. No numbers are synthetic or extrapolated.

---

## 1. Stage 5B & Stage 5B.1 — Robotic Manipulation Baselines

- **Suite**: Single-object pick-and-place (`cube_red`, `cube_blue`, `cube_green`, `cube_yellow`), relative placements (`NEXT_TO`, `LEFT_OF`, `RIGHT_OF`, `FRONT_OF`, `BEHIND`), stacking (`ON`), and 4-cube multi-object sequential container placement (`"Put all cubes inside the container"`).
- **Container Reliability Fix (Stage 5B.1)**: Container interior slots (`0.20 m x 0.20 m`) were balanced with `slot_spacing_m = 0.082 m` (`±0.041 m` offsets) alongside task-scoped `SafetyMonitor` permissions so the Panda finger housing clears container walls safely during sequential retreats.
- **Verification**: Logged execution artifacts under `artifacts/stage5b/exec_*.json` and regression tests in `tests/test_robotics_stage5b.py` + `tests/test_stage5b_multi_cube.py`.

---

## 2. Stage 6 — Predictive World Model Training & Evaluation

### 2.1 Dataset Composition & Zero-Leak Splitting
- **Source (`artifacts/stage6/dataset/dataset_metadata.json`)**: `13,534` transitions across `50` MuJoCo physics episodes (`horizon_s = 0.10 s`, `50` substeps per step, `sample_stride_steps = 25`, seed `202606`), spanning `5,637` contact-rich transitions with in-memory domain randomization (`mass_scale_range: [0.75, 1.375]`, `friction_scale_range: [0.75, 1.25]`).
- **Action Distribution**: `MOVE_TO_TARGET` (`7,305`), `APPROACH_OBJECT` (`2,523`), `DESCEND_TO_GRASP` (`927`), `RETREAT` (`765`), `LIFT_OBJECT` (`699`), `DESCEND_TO_PLACE` (`689`), `OPEN_GRIPPER` (`356`), `CLOSE_GRIPPER` (`270`).
- **Episode-Level Split (`split_manifest.json`)**:
  - Train: `9,690` transitions (`36` episodes; normalizers fit exclusively on training split)
  - Validation: `1,863` transitions (`7` episodes)
  - Held-Out Test: `1,981` transitions (`7` episodes; `7,924` valid visible object-steps)

### 2.2 Ensemble Architecture & Training (`training_metrics.json`)
- **Models**: `3` independent residual MLPs (seeds `101`, `202`, `303`), `state_dim = 71`, `action_dim = 27`, `hidden_dims = [256, 256, 256]`, `163,847` parameters/member.
- **Optimization**: `AdamW` (`lr = 0.0015`, `weight_decay = 1e-6`, `batch_size = 256`, `Smooth L1` `beta = 0.0005`, `velocity_loss_weight = 0.2`), max `120` epochs with patience `20`.
- **Training Outcome (`cuda`, `49.216 s` total)**: Mean best validation loss `0.000361`; mean final training loss `8.07e-5`.

### 2.3 Held-Out Test Evaluation (`evaluation_report.json`)

| Metric / Regime | World Model Ensemble | Persistence Baseline | Constant-Velocity Baseline |
| --- | --- | --- | --- |
| **1-Step Pos MAE (`0.10 s`)** | `0.262 mm` | `0.414 mm` (`+36.64%` WM gain) | `0.101 mm` |
| **1-Step Pos RMSE (`0.10 s`)** | `1.693 mm` | `3.387 mm` (`+50.01%` WM gain) | `1.341 mm` |
| **1-Step Vel MAE (`0.10 s`)** | `0.00231 m/s` | `0.00420 m/s` | `0.00177 m/s` |
| **Moving Subset MAE (`668` transitions)** | `0.558 mm` | `1.221 mm` (`+54.33%` WM gain) | `0.291 mm` |
| **`0.20 s` Rollout MAE (`181` rollouts)** | `0.462 mm` | `1.247 mm` | `0.393 mm` |
| **`0.50 s` Rollout MAE (`139` rollouts)** | **`1.811 mm`** | `3.524 mm` (`+48.61%` WM gain) | `1.959 mm` (**`+7.57%` WM gain**) |

- **Empirical Disagreement Uncertainty**: Overall `0.559 mm`, moving transitions `0.987 mm`, static transitions `0.342 mm`, high-uncertainty fraction `2.20%`.
- **Inference Latency (`cuda`)**: `2.785 ms` single-step mean (`5.168 ms` p95); `156.88 ms` full `1,981`-transition batch.
- **Design Implication**: Because `Constant-Velocity` achieves lower 1-step variance on uniform free-space transport steps while the learned ensemble excels on `0.50 s` multi-step rollouts, `LIFT_OBJECT`, and `DESCEND_TO_PLACE` corners, Stage 7 employs a hybrid `BaselineAwarePredictionPolicy`.

---

## 3. Stage 7 — Paired Baseline vs. Model-Based Benchmark

Executed identically under both methods across `10` paired MuJoCo trials (`artifacts/stage7/paired_evaluation_report.json`):

| Metric | Stage 4+5B Baseline | Stage 7 Model-Based |
| --- | --- | --- |
| **Success Count / Rate** | `9 / 10` (`90.0%`) | `10 / 10` (`100.0%`) |
| **95% Wilson Confidence Interval** | `[59.6%, 98.2%]` | `[72.2%, 100.0%]` |
| **Mean Camera Placement Error** | `1.035 cm` | `1.010 cm` |
| **Total Safety Stops** | `1` (`trial_09_occupied_slot_recovery`) | `0` |
| **Recovery Attempts / Success Rate** | `—` | `1` attempt / `100.0%` |
| **Model Fallback Frequency** | `—` | `10.0%` |
| **Mean Prediction Residual** | `—` | `3.683 cm` |
| **Mean Planning Time** | `0.99 ms` | `95.00 ms` |
| **Mean Execution Time** | `2.998 s` | `3.143 s` |

> **Statistical Methodological Note**: With `n = 10` paired trials, Wilson score confidence intervals remain broad (`[59.6%, 98.2%]` vs. `[72.2%, 100.0%]`). These paired trials serve as deterministic behavioral and recovery verification rather than statistically significant hypothesis testing of large-sample superiority.

---

## 4. Stage 8 — Dashboard End-to-End Verification

- **Automated Dashboard Acceptance Suite (`tests/test_stage8_dashboard.py`)**: `20` tests verifying package/UI dependencies, missing-artifact degradation, failed-execution preservation, JSON/CSV exports, session-isolated `MjModel`/`MjData`, thread-local offscreen renders, perception table non-leakage, preview-only non-actuation, controlled world-model demo, non-overwriting seeded experiment runs, MuJoCo end-to-end execution, and headless Streamlit `AppTest` navigation across all 7 pages.
- **Live Browser Verification (`http://127.0.0.1:8501`)**: Verified all 7 dashboard pages in Chromium against live Streamlit `Uvicorn` server, including interactive `PREVIEW PLAN` (`4` candidates, `cand_03_front`, `cost = 0.2001`) and `EXECUTE PLAN` for `"Move the red cube next to the blue cube"` (`dec_e85c3694`, `SUCCESS`, `1/1`, `cube_red` placed next to `cube_blue`, visible in Page 7 History).
