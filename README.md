# RoboMind AI

**RoboMind AI** is a modular, laptop-only robotics research platform for **Vision-Language-Action (VLA) robotic manipulation with action-conditioned predictive world modeling** inside the MuJoCo physics simulator — with zero physical robot hardware and zero cloud API dependencies.

> **Project Status (Stage 8 Complete — Final Research Dashboard & Integration):** All stages (0–8) are complete and verified across **307 passing `pytest` tests** (`tests/`), a **10/10 Stage 7 paired MuJoCo benchmark**, and a **7-page local Streamlit research dashboard** bound to `127.0.0.1`.

---

## Problem Statement

Autonomous tabletop manipulation from natural language requires tightly coupling visual grounding, geometric feasibility, compliant control, predictive dynamics, and collision-safe recovery. Most research prototypes rely on simulator oracle ground truth or execute open-loop plans without recovery. **RoboMind AI** enforces camera-only runtime perception, pairs a learned 3-member PyTorch dynamics ensemble with physics baselines under bounded `<= 0.50 s` rollouts, preserves an authoritative hardware safety monitor (`SafetyMonitor`), and exposes every subsystem transparently inside a session-isolated local research dashboard.

---

## Key Features

- **3D MuJoCo Tabletop Physics (Stage 1)**: Official Google DeepMind `mujoco_menagerie` Franka Emika Panda 7-DoF arm + tendon gripper, table, four dynamic `0.05 m` colored cubes, and a `0.20 m x 0.20 m` container.
- **Camera-Only RGB-D Perception (Stage 2)**: Synchronized `640x480` RGB + metric depth rendering (`overview` camera), HSV segmentation, depth deprojection into world coordinates, and annotated HUD exports.
- **Deterministic NLU & Spatial Grounding (Stage 3–4)**: Parses `PICK_UP` / `MOVE_OBJECT` intents across 7 spatial relations (`NEXT_TO`, `INSIDE`, `ON`, `LEFT_OF`, `RIGHT_OF`, `FRONT_OF`, `BEHIND`), 6 unary directions, and frame overrides (`OVERVIEW_CAMERA`, `WORLD`, `ROBOT_BASE`), resolved solely against Stage 2 detections.
- **7-DoF Control, Grasping & Multi-Object Pick-and-Place (Stage 5A–5B.1)**: Damped Least Squares IK, quintic trajectories, gravity compensation, task-scoped contact safety, calibrated Panda grasping, and sequential 4-cube container placement.
- **Object-Centric Predictive World Model (Stage 6)**: 3-member PyTorch MLP ensemble (`163,847` params/member) trained on `13,534` MuJoCo transitions (`50` domain-randomized episodes, episode-level split) predicting future cube poses, velocities, and empirical disagreement uncertainty.
- **Risk-Aware Model-Based Planning & Bounded Recovery (Stage 7)**: Multi-candidate generation (up to 8 candidates), hybrid `BaselineAwarePredictionPolicy`, normalized risk scoring, receding-horizon RGB-D re-grounding, `PredictionMonitor` residual tracking, and Scenarios A–G recovery.
- **Session-Isolated Local Research Dashboard (Stage 8)**: Dark-theme Streamlit + Plotly UI (`127.0.0.1`) with per-session private `MjModel`/`MjData`, thread-local offscreen rendering, preview-before-execute safety, custom experiment runner, execution history inspector, and JSON/CSV exports.

---

## System Architecture

```text
  Natural-Language Instruction
         │
         ▼
  Stage 3 CommandService ──(Stage 2 RGB-D SceneObservation; no sim truth)
         │
         ▼
  Stage 7 ModelBasedPlanner
    ├── CandidateGenerator (up to 8 Stage-4-feasible ActionPlans)
    ├── CandidateWorldModelEvaluator (<=0.50 s horizon, BaselineAwarePredictionPolicy)
    └── RiskAwareScorer (goal + collision risk + uncertainty + motion + complexity)
         │
         ▼
  ClosedLoopExecutor + ManipulationService (Stage 5A/5B DLS IK + Gripper + SafetyMonitor)
    ├── Re-grounding via fresh RGB-D at PICK & PLACE boundaries
    ├── PredictionMonitor (geometric fallback after 2 high residuals > 4.5 cm)
    └── RecoveryManager (bounded Scenarios A–G; halts cleanly on SAFETY_STOP / occlusion)
         │
         ▼
  Stage 8 Research Dashboard (http://127.0.0.1:8501)
    └── Overview | Simulator | Perception | Planning & Control | World Model | Benchmarks | History
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for package boundaries, session isolation details, and Windows OpenGL thread-local rendering design.

---

## Technical Stack

| Component | Technology | Stage |
| --- | --- | --- |
| Physics Simulation | MuJoCo (`mujoco 4.1.0`), Franka Panda MJCF | Stage 0+ |
| Numerical & Computer Vision | Python `3.11`, NumPy (`2.4.6`), OpenCV (`5.1.0.95`) | Stage 0 / 2+ |
| Predictive Dynamics | PyTorch (`torch 2.14.1+cu126` CUDA / CPU) | Stage 6+ |
| Research Dashboard & Charts | Streamlit (`1.68.0`), Plotly (`7.2.0`), Matplotlib, Pandas, Pillow | Stage 8 |
| Automated Verification | Pytest (`9.2.0`, `307` tests) | Stage 0–8 |

---

## Stage-by-Stage Development Summary

- **Stage 0 — Project Foundation**: Virtual environment, typed `configs/settings.py`, package layout, and pytest harness.
- **Stage 1 — 3D Robotics Simulation** ([docs/STAGE_1.md](docs/STAGE_1.md)): Franka Panda arm, tabletop scene (`robomind_scene.xml`), camera, and headless/viewer runners.
- **Stage 2 — Computer Vision & Perception** ([docs/STAGE_2.md](docs/STAGE_2.md)): `MuJoCoCamera` RGB-D capture, HSV segmentation, 3D localization, and `SceneUnderstanding`.
- **Stage 3 — Natural Language Understanding** ([docs/STAGE_3.md](docs/STAGE_3.md)): Rule-based parser, intent validator, and Stage 2 entity resolver.
- **Stage 4 — Task Planning & Spatial Reasoning** ([docs/STAGE_4.md](docs/STAGE_4.md)): Coordinate transforms, `ContainerSlotAllocator`, stacking geometry, and ordered `ActionPlan` synthesis.
- **Stage 5A — Kinematics & Trajectory Control** ([docs/STAGE_5A.md](docs/STAGE_5A.md)): 7-DoF DLS IK, quintic trajectories, gravity compensation, and `SafetyMonitor`.
- **Stage 5B / 5B.1 — Grasping & Multi-Object Pick-and-Place** ([docs/STAGE_5B.md](docs/STAGE_5B.md)): Gripper calibration, task-scoped contacts, camera verification, and 4-cube container placement.
- **Stage 6 — Predictive World Model** ([docs/STAGE_6.md](docs/STAGE_6.md)): `13,534`-transition dataset, 3-seed PyTorch MLP ensemble (`state_dim=71`, `action_dim=27`), baselines, and rollout evaluation.
- **Stage 7 — Model-Based Decision Making & Recovery** ([docs/STAGE_7.md](docs/STAGE_7.md)): Multi-candidate risk scoring, `<= 0.50 s` rollouts, closed-loop RGB-D monitoring, recovery Scenarios A–G, and paired benchmark.
- **Stage 8 — Research Dashboard & Integration** ([docs/FINAL_PROJECT_REPORT.md](docs/FINAL_PROJECT_REPORT.md)): 7-page Streamlit UI, isolated simulation sessions, live MuJoCo control, configurable experiments, JSON/CSV exports, and full project reports.

---

## World-Model Architecture & Dataset Summary

- **Offline Dataset (`artifacts/stage6/dataset/`)**: `13,534` MuJoCo physics transitions across `50` episodes (`horizon_s = 0.10 s`, `5,637` contact transitions, in-memory mass `0.75–1.375x` & friction `0.75–1.25x` randomization). Episode-level split: `9,690` train (`36` ep.), `1,863` validation (`7` ep.), `1,981` held-out test (`7` ep.).
- **Neural Architecture**: `3` independently seeded MLPs (`101`, `202`, `303`) with `hidden_dims = [256, 256, 256]` (`163,847` parameters/member), residual delta-state targets, `AdamW` (`lr = 0.0015`), and masked `Smooth L1` loss trained in `49.2 s` on `cuda` (`mean_best_val_loss = 0.000361`). Note: this is a compact **state-space dynamics model**, not a video-generative model.

---

## Experimental Results

Full methodology and confidence intervals are documented in [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md).

### Stage 6 Held-Out Dynamics Evaluation (`1,981` test transitions)
- **1-Step (`0.10 s`) Position MAE**: World Model `0.262 mm` vs. Persistence `0.414 mm` (**`+36.64%`**) vs. Constant-Velocity `0.101 mm` (`2.785 ms` CUDA single-step mean latency).
- **`0.50 s` 5-Step Rollout (`139` rollouts)**: World Model **`1.811 mm`** vs. Constant-Velocity `1.959 mm` (**`+7.57%`**) vs. Persistence `3.524 mm` (**`+48.61%`**).
- **Ensemble Uncertainty**: Moving transitions `0.987 mm` std vs. Static transitions `0.342 mm` std.

### Stage 7 Paired Manipulation Benchmark (`10` paired MuJoCo trials)
- **Stage 4+5B Baseline**: `9/10` (`90.0%`, 95% Wilson CI `[59.6%, 98.2%]`), `1` safety stop (`trial_09_occupied_slot_recovery`), mean camera error `1.035 cm`, planning time `0.99 ms`.
- **Stage 7 Model-Based**: **`10/10`** (`100.0%`, 95% Wilson CI `[72.2%, 100.0%]`), **`0` safety stops**, `1` recovery (`100.0%` recovery success), mean camera error `1.010 cm`, planning time `95.00 ms`.

### Stage 8 Live Dashboard Verification (`http://127.0.0.1:8501`)
- Verified all 7 dashboard pages in Chromium and ran `"Move the red cube next to the blue cube"` interactively via `PREVIEW PLAN` (`cand_03_front`, `4` candidates, `cost = 0.2001`) -> `EXECUTE PLAN` (`dec_e85c3694`, `SUCCESS`, `1/1`, `1.671 s`).

---

## Dashboard Screenshots

| Page 1 — System Overview | Page 4 — Planning & Execution (`SUCCESS`) | Page 5 — World Model Research |
| --- | --- | --- |
| ![Overview](artifacts/stage8/screenshots/01_overview.png) | ![Planning Execution](artifacts/stage8/screenshots/04_task_planning_execution.png) | ![World Model](artifacts/stage8/screenshots/05_world_model_research.png) |

---

## Installation & Setup (Windows PowerShell)

```powershell
cd F:\Robots\RoboMind-AI

# Create Python 3.11 virtual environment (if not already present)
py -3.11 -m venv .venv

# Install core simulation/vision/robotics dependencies
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# Install Stage 6 PyTorch CUDA/CPU ML dependencies
.\.venv\Scripts\python.exe -m pip install -r requirements-ml.txt

# Install Stage 8 Research Dashboard dependencies (Streamlit, Plotly, Matplotlib, Pandas, Pillow)
.\.venv\Scripts\python.exe -m pip install -r requirements-ui.txt
```

---

## Launching the Dashboard & Example Commands

```powershell
# 1. Verify UI dependencies without opening a server
.\.venv\Scripts\python.exe scripts\run_dashboard.py --check

# 2. Launch the local RoboMind AI Research Dashboard (bound to http://127.0.0.1:8501)
.\.venv\Scripts\python.exe scripts\run_dashboard.py
# Or using PowerShell helper:
powershell -ExecutionPolicy Bypass -File scripts\run_dashboard.ps1

# 3. Run Stage 7 CLI demo (headless or interactive MuJoCo 3D viewer)
.\.venv\Scripts\python.exe scripts\run_model_based_robot_demo.py --instruction "Move the red cube next to the blue cube" --headless
.\.venv\Scripts\python.exe scripts\run_model_based_robot_demo.py --instruction "Put all cubes inside the container"

# 4. Run paired benchmark or full 307-test regression suite
.\.venv\Scripts\python.exe scripts\evaluate_model_based_planning.py
.\.venv\Scripts\python.exe -m pytest
```

---

## Known Limitations & Research Contributions

- **Known Limitations**: Dashboard MuJoCo views render on-demand snapshot frames rather than continuous 60 Hz WebSocket video; Stage 7 paired benchmark size (`n = 10`) provides deterministic behavioral validation rather than large-sample hypothesis testing; runtime vision relies on calibrated HSV segmentation; completely occluded targets return `INCONCLUSIVE` rather than hallucinating poses.
- **Research Contributions**: End-to-end camera-grounded VLA manipulation pipeline in MuJoCo; strict separation between runtime RGB-D state encoding and offline simulator ground truth; empirical characterization showing constant-velocity superiority on ultra-short linear steps vs. ensemble gains on `0.50 s` rollouts and contact boundaries; hybrid prediction policy with residual-triggered geometric fallback; and a session-isolated research workbench unifying simulator, ML diagnostics, paired evaluation, and audit logs.

---

## Documentation Index

- [Final Project Report (Sections 1–17)](docs/FINAL_PROJECT_REPORT.md)
- [System Architecture](docs/ARCHITECTURE.md)
- [Experimental Methodology & Results](docs/EXPERIMENTS.md)
- [Model Attribution (Franka Panda Apache 2.0)](docs/MODEL_ATTRIBUTION.md)
- Stage Notes: [Stage 1](docs/STAGE_1.md) | [Stage 2](docs/STAGE_2.md) | [Stage 3](docs/STAGE_3.md) | [Stage 4](docs/STAGE_4.md) | [Stage 5A](docs/STAGE_5A.md) | [Stage 5B](docs/STAGE_5B.md) | [Stage 6](docs/STAGE_6.md) | [Stage 7](docs/STAGE_7.md)
