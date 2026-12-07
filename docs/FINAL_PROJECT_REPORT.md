# RoboMind AI — Final Project Report (`docs/FINAL_PROJECT_REPORT.md`)

## 1. Abstract

RoboMind AI is a modular, laptop-only Vision-Language-Action (VLA) robotic manipulation simulator with action-conditioned world modeling built on Python 3.11, MuJoCo 4.1.0, OpenCV, PyTorch (CUDA 12.6 / CPU), and Streamlit. Starting from raw rendered RGB-D camera observations of a simulated Franka Emika Panda tabletop environment, the platform interprets natural-language commands, resolves spatial references against visual detections, generates geometrically feasible candidate plans, evaluates short-horizon (`<= 0.50 s`) dynamics via a trained three-member neural world-model ensemble combined with physics baselines, ranks plans with normalized risk-aware scoring, executes manipulation trajectories in a closed loop with authoritative collision safeguards and bounded recovery, and presents every layer in an interactive 7-page local research dashboard. The completed codebase passes all 307 automated tests across Stages 0–8 and demonstrates `10/10` success (`0` safety stops) on its Stage 7 paired benchmark suite alongside verified browser-driven MuJoCo manipulation.

## 2. Motivation

Bridging high-level natural-language intent with physically consistent manipulation typically separates into fragmented prototypes: either language planners assume oracle object poses from simulator state, or learned dynamics models are trained without closed-loop execution safeguards. RoboMind AI investigates how a strictly camera-grounded perception stack, deterministic geometric planning, a lightweight object-centric predictive dynamics model, and conservative safety monitors can be integrated end-to-end on consumer laptop hardware without external cloud APIs or physical robot hardware.

## 3. Problem Definition

Given a tabletop workspace containing a 7-DoF Franka Panda robot arm, four dynamic colored cubes (`cube_red`, `cube_blue`, `cube_green`, `cube_yellow`), a container (`0.20 m x 0.20 m` interior), and a single calibrated overview RGB-D camera, the system must:

1. Convert natural-language manipulation requests into structured task intents grounded exclusively in runtime camera observations.
2. Plan collision-free pick, relative-placement, stacking, and multi-object container trajectories.
3. Learn an action-conditioned future-state predictor (`s_{t+1} = f_theta(s_t, a_t)`) from offline physics transitions and characterize where it improves upon kinematic baselines.
4. Select lower-risk plans and recover safely from target displacement or slot occupation while guaranteeing authoritative collision halts and conservative occlusion handling.
5. Expose all components through a session-isolated, non-mocked local research dashboard.

## 4. System Architecture

RoboMind AI follows a clean layered architecture (`configs/`, `simulation/`, `perception/`, `language/`, `planning/`, `robotics/`, `world_model/`, `dashboard/`), detailed in [docs/ARCHITECTURE.md](ARCHITECTURE.md). Runtime decision modules enforce strict information boundaries: runtime planning and world-model encoding read only Stage 2 RGB-D `SceneObservation` and robot proprioception (`RobotState`), while simulator ground-truth `qpos` is restricted strictly to physics telemetry UI, offline Stage 6 dataset generation, and offline error auditing.

## 5. Visual Perception (Stage 2)

Implemented in `perception/`, `MuJoCoCamera` wraps MuJoCo 4.1.0 offscreen RGB and metric depth rendering (`640x480`, `overview` camera). `ColorObjectDetector` extracts HSV masks and morphological components for all five target categories (`RED`, `BLUE`, `GREEN`, `YELLOW`, `PURPLE`), while `localization.py` deprojects valid median mask depths using camera intrinsics and extrinsics into world 3D coordinates (`SceneObservation`). Annotated bounding boxes, Turbo depth maps, and detection scores are exported without simulator ground-truth leakage.

## 6. Language Understanding (Stage 3)

Implemented in `language/`, `CommandService` normalizes user text, parses 2 high-level intents (`PICK_UP`, `MOVE_OBJECT`), 7 spatial relations (`NEXT_TO`, `INSIDE`, `ON`, `LEFT_OF`, `RIGHT_OF`, `FRONT_OF`, `BEHIND`), 6 unary directions, and frame overrides (`OVERVIEW_CAMERA`, `WORLD`, `ROBOT_BASE`) into validated `CommandIntent` schemas, and resolves selectors (`EXACT`, `NEAREST`, `FARTHEST`, `ALL`) against Stage 2 `SceneObservation` entities (`ParseResult`). Ambiguous or missing-object commands fail cleanly before planning.

## 7. Task Planning (Stage 4 & Stage 7)

Implemented in `planning/`, `PlacementPlanner` and `TaskPlanner` compute workspace/reach checks, reference-frame transforms, `ContainerSlotAllocator` grid coordinates (`slot_spacing_m = 0.082 m`), stacking offsets (`ON`), and ordered multi-object plans. In Stage 7, `CandidateGenerator` generates up to 8 Stage-4-valid candidate variants (`NEXT_TO` cardinal directions, `+20 mm` clearance options, container slots, and multi-cube orderings) for world-model evaluation and deterministic normalized risk scoring (`RiskAwareScorer`).

## 8. Robot Kinematics and Control (Stage 5A)

Implemented in `robotics/`, a 7-DoF Damped Least Squares Inverse Kinematics solver (`DampedLeastSquaresIKSolver`) with multi-seed fallback converts Cartesian end-effector targets into joint configurations respecting Panda joint limits. `trajectory.py` generates smooth quintic time-parameterized Cartesian/joint trajectories executed via position-controlled MuJoCo actuators with gravity feedforward compensation (`RobotController`) and continuous contact/workspace supervision (`SafetyMonitor`).

## 9. Pick-and-Place Manipulation (Stage 5B / 5B.1)

`GraspPlanner`, `GripperController`, `ManipulationService`, and `PlanExecutor` calibrate top-down Panda grasp heights (`finger_joint` slide actuation), apply task-scoped contact permissions so planned cube/table contacts are distinguished from unexpected collisions, verify lifts via contact + RGB-D height checks, verify final placement via camera re-localization, and reliably place all four cubes sequentially into the `0.20 m x 0.20 m` container.

## 10. Predictive World Model (Stage 6)

Implemented in `world_model/`, the predictive module learns an **object-centric state-space dynamics ensemble** (`71`-D normalized robot + 4-cube state, `27`-D primitive action encoding -> predicted delta positions/velocities + empirical ensemble standard deviation across `3` seeded 3x256 MLPs). Trained on `13,534` transitions (`50` domain-randomized MuJoCo episodes, zero-leak episode split), the ensemble reduces 1-step Position MAE by `+36.64%` over Persistence (`0.262 mm` vs `0.414 mm`) and outperforms Constant-Velocity on `0.50 s` multi-step rollouts (`1.811 mm` vs `1.959 mm`, `+7.57%`) as well as contact-transition regimes.

## 11. Model-Based Decision Making & Closed-Loop Recovery (Stage 7)

`ModelBasedPlanner`, `CandidateWorldModelEvaluator`, `BaselineAwarePredictionPolicy`, `ClosedLoopExecutor`, `PredictionMonitor`, and `RecoveryManager` unite Stage 6 predictions with Stage 5B execution:
- Candidate probes remain bounded within `<= 0.50 s` (`0.10 s` steps), with explicit checkpoint schema verification and stacking base vertical clearance exemptions.
- `BaselineAwarePredictionPolicy` routes contact/verify actions to geometry-only, short transport steps to constant velocity, and `0.30–0.50 s` / `LIFT_OBJECT` / `DESCEND_TO_PLACE` rollouts to the Stage 6 ensemble (falling back after 2 consecutive high residuals `> 0.045 m`).
- `ClosedLoopExecutor` re-captures RGB-D frames at `PICK`/`PLACE` boundaries and delegates bounded recovery across Scenarios A–G (`max_recovery_attempts = 3`), always halting on authoritative `SAFETY_STOP` and returning `INCONCLUSIVE` on occlusion.

## 12. Experimental Methodology

Evaluations combine (1) held-out episode-split regression on `1,981` MuJoCo test transitions and `139` 5-step (`0.50 s`) rollouts comparing against Persistence and Constant-Velocity baselines; (2) `10` paired MuJoCo trials comparing Stage 4+5B Baseline against Stage 7 Model-Based under identical initial cube setups and injected disturbances; (3) `307` automated `pytest` checks across Stages 0–8; and (4) live browser-driven end-to-end execution in the Streamlit dashboard. Details appear in [docs/EXPERIMENTS.md](EXPERIMENTS.md).

## 13. Results

- **World Model Accuracy**: `0.262 mm` 1-step MAE (`2.785 ms` CUDA inference mean); `1.811 mm` 5-step (`0.50 s`) rollout MAE beating both Persistence (`3.524 mm`) and Constant-Velocity (`1.959 mm`); empirical disagreement tracks moving (`0.987 mm`) vs. static (`0.342 mm`) regimes.
- **Paired Manipulation Benchmark (`10` trials)**: Stage 7 achieved `10/10` (`100.0%`, 95% Wilson CI `[72.2%, 100.0%]`) with `0` safety stops (`1.010 cm` mean camera error, `95.00 ms` planning time) vs. Baseline `9/10` (`90.0%`, CI `[59.6%, 98.2%]`, `1` safety stop on `trial_09_occupied_slot_recovery`, `1.035 cm` error, `0.99 ms` planning time).
- **Integrated Dashboard Verification (Stage 8)**: All 7 pages verified in Chromium (`http://127.0.0.1:8501`) with `dec_e85c3694` (`"Move the red cube next to the blue cube"`) planning `4` candidates (`cand_03_front`, `cost = 0.2001`) and executing to `SUCCESS` (`1/1` tasks, `1.671 s`).

## 14. Limitations

1. **Snapshot Rendering vs. Continuous Streaming**: Dashboard simulator frames render on demand via offscreen MuJoCo `Renderer` calls on a per-thread lifecycle rather than pushing live 60 Hz video frames over WebSockets.
2. **Small Benchmark Sample Size**: Ten paired trials provide deterministic regression coverage rather than large-sample statistical power.
3. **Rigid-Body Local Rollouts & Color Segmentation**: World-model evaluation probes bounded `0.50 s` release neighborhoods rather than full-horizon deformable/cluttered physics; perception relies on calibrated HSV segmentation under fixed lighting.
4. **Occluded Targets**: By design, unseen objects are never guessed and trigger `INCONCLUSIVE`.

## 15. Future Work

- Multi-view camera fusion to mitigate container-wall and arm self-occlusion.
- Latent/point-cloud visual encoders generalizing beyond fixed-color cubes.
- Probabilistic ensemble calibration (`NLL` / conformal bounds) and larger randomized benchmark suites (`n >= 50`).
- Optional asynchronous WebRTC frame streaming if real-time telemetry playback is desired.

## 16. Conclusion

RoboMind AI delivers a complete, reproducible, laptop-only Vision-Language-Action research stack connecting MuJoCo physics, RGB-D perception, natural-language task parsing, risk-aware planning, learned world-model rollouts, closed-loop execution with bounded recovery, and a session-safe 7-page local research dashboard.

## 17. References & Software Attributions

1. **MuJoCo Physics Engine (`mujoco 4.1.0`)**: Google DeepMind, *MuJoCo: Multi-Joint dynamics with Contact* (`https://mujoco.org/`).
2. **Franka Emika Panda MJCF Model**: Google DeepMind `mujoco_menagerie` (`franka_emika_panda/`, Apache License 2.0, commit `526cc497b73413ecd990200b926be9357c6e6b26`; see [docs/MODEL_ATTRIBUTION.md](MODEL_ATTRIBUTION.md)).
3. **PyTorch (`torch 2.14.1+cu126`)**: Neural dynamics ensemble training and GPU inference.
4. **OpenCV (`opencv-python 5.1.0.95`) & NumPy (`2.4.6`)**: RGB-D segmentation, depth deprojection, and visualization overlays.
5. **Streamlit (`1.68.0`), Plotly (`7.2.0`), Matplotlib (`3.11.2`), Pandas (`3.1.2`), Pillow (`13.0.0`)**: Stage 8 local research dashboard UI and interactive plotting.
6. **Pytest (`9.2.0`)**: Automated unit and MuJoCo integration testing (`307` tests).
