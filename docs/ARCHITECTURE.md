# RoboMind AI — System Architecture (`docs/ARCHITECTURE.md`)

## 1. End-to-End Subsystem Flow

```text
  [MuJoCo 4.1.0 Scene: Franka Panda + Table + 4 Cubes + Container]
          │  (MJCF + physics stepping, isolated per user session)
          ▼
  [Stage 2: perception/]  overview RGB-D MuJoCoCamera -> HSV masks -> 3D deprojection
          │  SceneObservation (zero simulator ground truth at runtime)
          ▼
  [Stage 3: language/]    CommandService -> normalization -> CommandIntent -> entity binding
          │  ParseResult
          ▼
  [Stage 4 & 7: planning/]
     ├── CandidateGenerator      -> up to 8 Stage-4-feasible CandidatePlans
     ├── CandidateWorldModelEvaluator (<= 0.50 s horizon, Stage 6 ensemble + prediction policy)
     └── RiskAwareScorer         -> deterministic normalized cost ranking
          │  ModelBasedPlanResult / ActionPlan
          ▼
  [Stage 5A/5B & 7: robotics/]
     ├── ClosedLoopExecutor      -> phase-boundary RGB-D re-grounding (PICK, PLACE)
     ├── ManipulationService     -> 7-DoF DLS IK, quintic trajectories, Panda gripper, camera verify
     ├── SafetyMonitor           -> authoritative hardware/contact boundary (SAFETY_STOP halt)
     ├── PredictionMonitor       -> residual tracking (fallback after 2 high residuals)
     └── RecoveryManager         -> bounded recovery across Scenarios A–G
          │  DecisionExecutionReport / PlanExecutionResult
          ▼
  [Stage 8: dashboard/]   Session-isolated Streamlit UI (127.0.0.1) + Plotly + JSON/CSV exports
```

---

## 2. Package Responsibilities

| Package | Responsibility | Strict Boundary |
| --- | --- | --- |
| `configs/` | Centralized dataclasses & JSON loaders (`settings.py`, `*.json`) | Resolves all paths via `PathConfig` |
| `simulation/` | `RoboMindEnvironment`, `SimulationRunner`, `model_loader.py` | Owns MuJoCo `MjModel`/`MjData`; ground truth reads reserved for Stage 1 telemetry and offline dataset/eval scripts |
| `perception/` | `MuJoCoCamera`, `ColorObjectDetector`, `localization.py`, `SceneUnderstanding`, `visualization.py` | Operates solely on rendered RGB-D camera frames and calibrated extrinsics/intrinsics |
| `language/` | Deterministic rule-based NLU (`normalizer`, `command_parser`, `command_validator`, `entity_resolver`, `CommandService`) | Validates intents and binds entities strictly against runtime `SceneObservation` |
| `planning/` | `geometry.py`, `spatial_reasoning.py`, `object_selector.py`, `placement_planner.py`, `task_planner.py`, `candidate_generator.py`, `risk_evaluator.py`, `model_based_planner.py` | Computes collision-free tabletop/container/stacking poses and scores multi-candidate trajectories |
| `robotics/` | `robot_state.py`, `ik_solver.py`, `trajectory.py`, `robot_controller.py`, `safety_monitor.py`, `execution_service.py`, `gripper_controller.py`, `grasp_planner.py`, `manipulation_service.py`, `plan_executor.py`, `closed_loop_executor.py`, `recovery_manager.py`, `decision_execution_service.py` | Enforces joint limits, gravity compensation, task-scoped contact policy, and camera placement verification |
| `world_model/` | `schemas.py`, `state_encoder.py`, `action_encoder.py`, `dataset.py`, `data_collection.py`, `dynamics_model.py`, `ensemble.py`, `training.py`, `evaluation.py`, `predictor.py`, `prediction_policy.py`, `candidate_evaluator.py`, `prediction_monitor.py`, `stage7_evaluation.py`, `visualization.py` | Separates runtime `RuntimeObservationEncoder` (camera + joints only) from offline `OfflineSimulatorStateReader` |
| `dashboard/` | Modular Streamlit UI (`app.py`, `components/`, `pages/`, `services/`, `styles/`, `utils/`) | Orchestrates existing services; contains no duplicated kinematics, IK, NLU, or dynamics logic |

---

## 3. Session Isolation, Locking & OpenGL Rendering Pattern (Stage 8)

Streamlit executes user interactions across multiple Tornado/worker script runs and worker threads:

1. **Per-Session Simulation Context (`SessionSimulationRegistry`)**:
   - Stored server-side via `@st.cache_resource` rather than serializing large `MjData` structs inside `st.session_state` (`st.session_state["robomind_session_id"]` holds only a 12-character hex UUID).
   - Each session receives an independent `SessionSimulationContext` containing its own private `SimulationRunner` (`MjModel`, `MjData`), `threading.RLock()` execution guard (`is_busy`), cached lightweight RGB/depth/annotated `ndarray` snapshots, and preview/execution state.
   - Immutable Stage 6 PyTorch checkpoints are loaded once in `eval()` mode and shared read-only across sessions.
2. **Thread-Local MuJoCo Renderer Lifecycle (Windows WGL Safety)**:
   - On Windows, GLFW/WGL offscreen OpenGL contexts bind to the creating thread. Caching a long-lived `mujoco.Renderer` across Streamlit worker reruns produces invalid/black framebuffers when a rerun executes on a different thread.
   - All dashboard camera renders (`capture_camera_view`, `refresh_perception`, `move_to_safe_home`, and `execute_instruction`) instantiate and deterministically `.close()` their `MuJoCoCamera` / `mujoco.Renderer` inside the acquiring thread under the session `RLock`.
3. **Explicit Execution Guard**:
   - Preview (`PREVIEW PLAN`) updates `latest_preview` strictly from perception without actuating joints.
   - Robot actuation occurs only upon an explicit button press (`EXECUTE PLAN`, `Move Robot to Safe Home`, `Reset Sim`, or `START EXPERIMENT`), preventing Streamlit reruns from triggering unintended physical actions.

---

## 4. Artifact & Configuration Storage Layout

- `configs/`: `default_config.json`, `stage1_config.json`, `perception_config.json`, `language_config.json`, `planning_config.json`, `robotics_config.json`, `world_model_config.json`, `stage7_config.json`.
- `artifacts/stage2/`: perception RGB/depth/annotated images & `scene_observation.json`.
- `artifacts/stage4/`: saved baseline `ActionPlan` examples.
- `artifacts/stage5b/`: `exec_*.json` manipulation reports.
- `artifacts/stage6/`: `dataset/transitions.npz`, `dataset/dataset_metadata.json`, `checkpoints/member_{0,1,2}.pt`, `checkpoints/normalizers.json`, `checkpoints/training_metrics.json`, `evaluation_report.json`.
- `artifacts/stage7/`: `paired_evaluation_report.json`, `dec_*.json`, `decision_preview.png`.
- `artifacts/stage8/`: `executions/dec_*.json`, `experiments/exp_*.json` + `.csv`, `perception/`, `screenshots/`.
