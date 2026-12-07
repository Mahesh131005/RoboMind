# Stage 7 — Model-Based Decision Making, Closed-Loop Planning & Intelligent Recovery

Stage 7 integrates RoboMind AI's trained PyTorch action-conditioned dynamics ensemble (Stage 6) into autonomous candidate selection (Stage 4) and closed-loop manipulation with bounded recovery (Stage 5B).

---

## 1. Architecture Overview

```text
Natural-Language Instruction
        │
        ▼
Stage 3 CommandService (deterministic parsing & Stage 2 entity grounding)
        │
        ▼
Stage 7 CandidateGenerator (up to 8 Stage-4-valid candidate ActionPlans)
        │
        ├──▶ Stage 6 RuntimeObservationEncoder (RGB-D + RobotState -> WorldState; no sim truth)
        │
        ▼
CandidateWorldModelEvaluator (<= 0.50 s bounded horizon, 0.10 s steps)
  ├── BaselineAwarePredictionPolicy (Geometry-Only / Constant-Velocity / Stage 6 Ensemble)
  └── Explicit checkpoint compatibility & schema verification (Stage 6 ensemble_config.json)
        │
        ▼
RiskAwareScorer (normalized goal + collision risk + uncertainty + motion + complexity)
        │
        ▼
ClosedLoopExecutor (receding-horizon RGB-D re-grounding after PICK & PLACE)
  ├── Stage 5B ManipulationService & authoritative SafetyMonitor
  ├── PredictionMonitor (observed vs. predicted residuals; consecutive-mismatch fallback)
  └── RecoveryManager (bounded scenarios A–G; halts cleanly on SAFETY_STOP & occlusion)
        │
        ▼
Structured DecisionExecutionReport (artifacts/stage7/<decision_id>.json + decision_preview.png)
```

---

## 2. Module Inventory

| Module / File | Role |
| --- | --- |
| `configs/stage7_config.json` | Centralized configuration for checkpoint schema, candidate limits, rollout horizon, policy thresholds, risk weights, residual limits, and bounded recovery limits |
| `planning/candidate_generator.py` | `CandidateGenerator`, `CandidatePlan` — generates up to `8` Stage-4-compliant candidates (`NEXT_TO` cardinal directions, `+20 mm` clearance variants, container corner slots, multi-object execution orderings) |
| `planning/risk_evaluator.py` | `RiskAwareScorer`, `ScoredCandidate` — hard-rejects infeasible/colliding/ultra-uncertain candidates; ranks survivors via normalized weighted cost |
| `planning/model_based_planner.py` | `ModelBasedPlanner`, `ModelBasedPlanResult`, `create_model_based_plan` — end-to-end decision pipeline from instruction or `ParseResult` |
| `world_model/prediction_policy.py` | `verify_world_model_checkpoints`, `BaselineAwarePredictionPolicy` — validates Stage 6 artifacts (`schema_version="1.0.0"`, `num_members=3`, metadata) and selects `GEOMETRY_ONLY_FALLBACK`, `CONSTANT_VELOCITY_BASELINE`, or `LEARNED_WORLD_MODEL` |
| `world_model/candidate_evaluator.py` | `CandidateWorldModelEvaluator`, `CandidateEvaluation` — rolls out local `<= 0.50 s` trajectory probes in `0.10 s` increments using only camera-derived `WorldState` |
| `world_model/prediction_monitor.py` | `PredictionMonitor`, `PredictionResidualRecord` — logs predicted vs. fresh-RGB-D state residuals and triggers geometric fallback after `2` consecutive exceedances without misclassifying residuals as hardware collisions |
| `robotics/closed_loop_executor.py` | `ClosedLoopExecutor`, `ClosedLoopExecutionResult` — monitors `PICK` and `PLACE` phase boundaries with fresh RGB-D observations and residual checks |
| `robotics/recovery_manager.py` | `RecoveryManager`, `RecoveryScenario`, `RecoveryResult` — deterministic diagnosis and bounded recovery across Scenarios A–G |
| `robotics/decision_execution_service.py` | `DecisionExecutionService`, `DecisionExecutionReport` — unified runtime API combining Stage 7 model-based planning, closed-loop execution, recovery, and JSON decision logging |
| `world_model/visualization.py` | `render_stage7_decision_overlay`, `save_stage7_decision_visualization` — renders camera-projected candidate targets, selected slot, and ranked cost table |
| `world_model/stage7_evaluation.py` | `default_paired_trial_suite`, `run_paired_evaluation` — paired 10-trial Stage 4+5B vs. Stage 7 comparison benchmark |
| `scripts/run_model_based_robot_demo.py` | End-to-end CLI demo (headless or MuJoCo 3D viewer) writing decision JSON and preview PNG |
| `scripts/evaluate_model_based_planning.py` | CLI runner saving `artifacts/stage7/paired_evaluation_report.json` |

---

## 3. Decision-Making & Prediction Design

### 3.1 Strict Runtime Information Boundary
- At runtime, `ModelBasedPlanner` and `ClosedLoopExecutor` construct `WorldState` exclusively through Stage 6's `RuntimeObservationEncoder`, which consumes Stage 2 camera detections (`SceneObservation`) and `RobotState`.
- Simulator ground-truth cube states (`MuJoCoEnvironment.get_cube_state`) are **never** passed to runtime candidate generation, world-model evaluation, prediction monitoring, or recovery logic. Offline ground truth is used strictly by the offline paired evaluation script for baseline placement error auditing.

### 3.2 Bounded `<= 0.50 s` Candidate Evaluation
Multi-second full pick-and-place plans exceed the `0.50 s` open-loop horizon on which Stage 6's ensemble outperforms constant-velocity baselines. Rather than rolling out multi-second trajectories open-loop, `CandidateWorldModelEvaluator`:
- Uses `step_horizon_s = 0.10 s` and `max_rollout_steps = 5` (`max_rollout_horizon_s = 0.50 s`).
- For `PICK_UP`, evaluates a local `0.50 s` `LIFT_OBJECT` rollout from the current observation.
- For `MOVE_OBJECT`, probes the release neighborhood using a local `0.50 s` (`4 × DESCEND_TO_PLACE + 1 × OPEN_GRIPPER`) window starting `0.05 m` above the candidate's release hand pose, evaluating predicted cube settling, neighbor proximity, and ensemble disagreement (`pos_std`, `vel_std`).
- For vertical stacking (`SpatialRelation.ON`), intentionally exempts the designated base cube (`destination_object_id`) from horizontal overlap rejection when vertical clearance `|goal_z - base_z| >= 0.035 m`, while continuing to enforce proximity clearance against all non-base neighbors.

### 3.3 Baseline-Aware Prediction Policy
`BaselineAwarePredictionPolicy` routes each prediction query cleanly:
1. **`GEOMETRY_ONLY_FALLBACK`**: Selected whenever the target object is occluded (`visible=False`), `verify_world_model_checkpoints` cannot verify an ensemble, or `consecutive_high_residuals >= 2`. Also forced for pure contact/audit phases (`CLOSE_GRIPPER`, `VERIFY_PLACEMENT`).
2. **`CONSTANT_VELOCITY_BASELINE`**: Selected for short horizons (`< 0.30 s`) in free-space transport/approach/retreat phases (`APPROACH_OBJECT`, `MOVE_TO_TARGET`, `RETREAT`, `DESCEND_TO_GRASP`, `OPEN_GRIPPER`) where Stage 6 offline evaluation showed constant-velocity baselines to be lower variance than neural rollouts.
3. **`LEARNED_WORLD_MODEL`**: Selected for `LIFT_OBJECT`, `DESCEND_TO_PLACE`, and `0.30–0.50 s` rollouts when checkpoints are verified, the target is visible, and residual history is healthy.

### 3.4 Risk-Aware Scoring Function
`RiskAwareScorer` applies two hard gates before ranking:
- Reject (`total_cost = inf`) if `not candidate.is_geometrically_feasible`
- Reject if `predicted_collision_risk >= 0.85`
- Reject if `uncertainty_score >= 0.025 m`

For surviving candidates, total cost is computed with normalized terms (`goal_scale_m=0.15`, `uncertainty_scale_m=0.005`, `motion_scale_m=1.20`, `complexity_scale=4.0`):

$$\text{cost} = 0.45\,\hat{d}_{\text{goal}} + 0.25\,r_{\text{col}} + 0.15\,\hat{u}_{\text{ens}} + 0.10\,\hat{d}_{\text{motion}} + 0.05\,\hat{c}_{\text{plan}}$$

Deterministic tie-breaking preserves exact reproducibility (`(total_cost, candidate_id)`).

---

## 4. Closed-Loop Monitoring & Recovery Scenarios (A–G)

`ClosedLoopExecutor` re-captures fresh RGB-D observations via Stage 2 `MuJoCoCamera` + `SceneUnderstanding` at `PICK` and `PLACE` boundaries:

| Scenario | Trigger / Condition | Recovery Action (`RecoveryManager`) |
| --- | --- | --- |
| **A. Object Displaced** | Pre-pick or phase check detects target displaced beyond re-alignment threshold or grasp failure | Re-observe via RGB-D and replan against updated pose |
| **B. Target Occupied** | Fresh pre-place RGB-D detects obstacle cube inside candidate footprint (`is_placement_pose_occupied`) | Re-plan alternative collision-free candidate (`alt_candidate`) |
| **C. High Prediction Residual** | `PredictionMonitor` observes residual `> 0.045 m` (`0.45 m/s`); after `2` consecutive exceedances | Switch policy to `GEOMETRY_ONLY_FALLBACK` and replan without inventing a collision stop |
| **D. Grasp Failed** | `GRASP_FAILED` status with target still visible on table | `BOUNDED_GRASP_RETRY` with fresh RGB-D pick pose |
| **E. Object Dropped** | Held cube loses grasp contact during transit **and** appears in fresh camera frame | `REPLAN_FROM_FRESH_OBSERVATION`; halts as `INCONCLUSIVE` if missing |
| **F. Object Occluded** | Target absent in fresh `SceneObservation` | Never hallucinates a hidden pose; returns `INCONCLUSIVE` cleanly |
| **G. Unexpected Collision (`SAFETY_STOP`)** | Stage 5B `SafetyMonitor` raises `SAFETY_STOP` | Authoritative `SAFETY_STOP_HALT`; never blindly clears or overrides safety stops |

All replanning/recovery loops are strictly capped by `max_replan_attempts = 2` and `max_recovery_attempts = 3`.

---

## 5. Paired Evaluation Results (Baseline Stage 4+5B vs. Stage 7)

All 10 paired trials were executed in MuJoCo (`robomind_scene.xml`, PyTorch CUDA/CPU auto-device) via `scripts/evaluate_model_based_planning.py` and recorded in `artifacts/stage7/paired_evaluation_report.json`:

### Summary Metrics (10 Paired Trials)

| Metric | Stage 4+5B Baseline | Stage 7 Model-Based |
| --- | --- | --- |
| **Task Success Count / Rate** | `9 / 10` (`90.0%`) | **`10 / 10` (`100.0%`)** |
| **Mean Camera Placement Error** | `1.035 cm` (`0.01035 m`) | `1.010 cm` (`0.01010 m`) |
| **Total Unexpected Safety Stops** | `1` | **`0`** |
| **Recovery Attempts / Success Rate** | `—` | `1` attempt / `100.0%` (`1.0`) |
| **Model Fallback Frequency** | `—` | `10.0%` (`0.1`) |
| **Mean Prediction Residual** | `—` | `3.683 cm` (`0.03683 m`) |
| **Mean Planning Time** | `0.99 ms` | `95.00 ms` |
| **Mean Execution Time** | `2.998 s` | `3.143 s` |

### Per-Trial Breakdown

| Trial ID | Category | Disturbance | Baseline Status (Err) | Stage 7 Status (Selected, Err, Notes) |
| --- | --- | --- | --- | --- |
| `trial_01_next_to` | `next_to` | None | `SUCCESS` (`0.689 cm`) | `SUCCESS` (`cand_02_left`, `0.628 cm`, 4 cands) |
| `trial_02_left_right` | `left_right` | None | `SUCCESS` (`0.665 cm`) | `SUCCESS` (`cand_02_clearance_20mm`, `0.721 cm`, 2 cands) |
| `trial_03_nearest` | `nearest_object` | None | `SUCCESS` (`1.103 cm`) | `SUCCESS` (`cand_01_nominal`, `1.103 cm`, 2 cands) |
| `trial_04_container_single` | `container_single` | None | `SUCCESS` (`1.879 cm`) | `SUCCESS` (`cand_02_slot_2`, `1.861 cm`, 4 cands) |
| `trial_05_stack` | `stacking` | None | `SUCCESS` (`0.806 cm`) | `SUCCESS` (`cand_01_nominal`, `0.806 cm`, stack-base exemption) |
| `trial_06_container_all` | `container_multi_object` | None | `SUCCESS` (`1.735 cm`, 4/4) | `SUCCESS` (`cand_03_left_to_right_y`, `1.636 cm`, 4/4) |
| `trial_07_perturbed_layout_a` | `perturbed_positions` | None | `SUCCESS` (`0.785 cm`) | `SUCCESS` (`cand_04_behind`, `0.777 cm`, 3 cands) |
| `trial_08_perturbed_layout_b` | `perturbed_positions` | None | `SUCCESS` (`0.871 cm`) | `SUCCESS` (`cand_02_clearance_20mm`, `0.825 cm`, 2 cands) |
| `trial_09_occupied_slot_recovery` | `occupied_slot_recovery` | `pre_place_occupy` | `FAILED` (`1` `SAFETY_STOP`) | `SUCCESS` (`cand_02_left`, `0.961 cm`, `1` recovery, `0` stops) |
| `trial_10_displaced_object_recovery` | `displaced_object_recovery` | `pre_pick_shift` | `SUCCESS` (`0.779 cm`) | `SUCCESS` (`cand_01_nominal`, `0.780 cm`) |

**Key Observations:**
- Stage 7 improves planning overhead only modestly (`~95 ms` vs. `< 1 ms` geometric baseline, dominated on the first trial by PyTorch/CUDA warm-up) while eliminating the `trial_09` occupied-target collision (`0` vs `1` safety stop) through pre-place RGB-D detection and candidate switching (`recovery_success_rate = 100%`).
- In `trial_10_displaced_object_recovery`, the `pre_pick_shift` (`-0.06 m, -0.05 m`) occurred cleanly inside Stage 5B's grasp envelope for both baseline and Stage 7 because `PlanExecutor` already executes each task with Stage 5B pre-grasp vision refinement when requested. In explicit `RecoveryManager` unit/MuJoCo scenarios (`tests/test_stage7.py`), non-trivial pre-pick displacement (`test_recovery_object_displaced_reobserves_and_replans`) triggers RGB-D re-localization cleanly.

---

## 6. Known Limitations & Safety Invariants

1. **Planning Latency**: Multi-candidate PyTorch rollouts add `~40–110 ms` per decision (plus initial CUDA/checkpoint warm-up on the first call in a process).
2. **Rigid-Body Local Probe Scope**: Candidate world-model rollouts probe a bounded `0.50 s` release window rather than simulating long multi-cube contact chains; residual monitoring covers execution divergence at runtime.
3. **Occlusion Conservative Halt**: When an object disappears from RGB-D view, RoboMind intentionally refuses to guess occluded coordinates and returns `INCONCLUSIVE`.
4. **Authoritative Safety Boundary**: Stage 5B `SafetyMonitor` remains non-bypassable; any `SAFETY_STOP` halts execution until fresh external/operator safety validation.

---

## 7. Quickstart Commands (Windows PowerShell)

```powershell
# Run end-to-end Stage 7 headless demo (writes JSON report + preview PNG)
.\.venv\Scripts\python.exe scripts\run_model_based_robot_demo.py --instruction "Move the red cube next to the blue cube" --headless

# Run interactive 3D MuJoCo viewer demo
.\.venv\Scripts\python.exe scripts\run_model_based_robot_demo.py --instruction "Put all cubes inside the container"

# Run the 10-trial paired baseline vs. Stage 7 benchmark
.\.venv\Scripts\python.exe scripts\evaluate_model_based_planning.py

# Run all 42 Stage 7 unit & MuJoCo integration tests
.\.venv\Scripts\python.exe -m pytest tests\test_stage7.py -v
```
