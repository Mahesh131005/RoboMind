# Stage 5B — Robotic Grasping and Pick-and-Place Execution

## Overview

Stage 5B completes the end-to-end physical manipulation loop in MuJoCo: **RGB-D Perception (Stage 2) → Natural Language Understanding (Stage 3) → Task & Spatial Planning (Stage 4) → 7-DoF IK, Trajectory, Gripper, Safety & Execution (Stages 5A/5B) → Camera-Based Verification**.

## Gripper Model & Calibration (`robotics/gripper_controller.py`)

Measured empirically on `assets/robots/franka_emika_panda/panda.xml` (`actuator8`, `finger_joint1`, `finger_joint2`):

- **Open command**: `ctrl = 255.0` → `finger_joint1 = finger_joint2 = 0.04000 m`, total opening = **`0.08000 m`** (`8.0 cm`).
- **Closed command**: `ctrl = 0.0` → `finger_joint1 = finger_joint2 ≈ 0.00002 m`, total opening = **`0.00005 m`** (`~0.0 cm`).
- **Linear mapping**: `ctrl = (width_m / 0.080) * 255.0` (verified at `ctrl = 127.5` → `0.04006 m`).
- **Synchronization**: `<equality>` constraint keeps `|f1 - f2| < 0.0001 m`.
- **Independence**: `GripperController` writes ONLY `actuator8` (`ctrl[7]`), never overwriting arm actuators `0..6`.
- **Holding 0.08 kg Cube**: Closing onto a `0.050 m` cube settles at `f1 = f2 ≈ 0.0250 m` (`0.0500 m` opening) with `24` fingertip pad contacts (`12` left, `12` right) and lifts `0.08 kg` cleanly with zero slip under the existing `robomind_scene.xml` friction (`1.0 0.005 0.001`).

## Grasp Geometry & Offsets (`robotics/grasp_planner.py`)

Measured between `hand` body (`body_id = 9`) and finger collision geoms:

- **`hand` to `fingertip_pad_collision_1` center**: **`0.103 m`** (`10.29 cm` along `-Z` in top-down orientation).
- **`hand` to lowest fingertip pad edge**: **`0.1114 m`** (`11.14 cm`).
- For a `5 cm` cube resting on `table_top_z = 0.0` (`cube_center_z = 0.025 m`):
  - **Pre-grasp hand Z**: `0.258 m` (`+0.130 m` clearance).
  - **Grasp hand Z**: `0.128 m` (fingertip bottom at `0.0166 m` — `1.66 cm` clear above tabletop).
  - **Lift hand Z**: `0.308 m` (`+0.180 m`, clearing `0.075 m` container walls and `0.050 m` cubes).
  - **Release width**: Opens compactly (`0.056 m = cube_size + 0.006 m`) before vertical retreat to avoid touching container walls or neighboring cubes, then opens fully to `0.080 m` above obstacles.
  - **Release height**: `place_release_clearance_z_m = 0.011 m` (`release_z = 0.149 m` on the `0.010 m` container floor), keeping the Panda hand housing bottom (`z = 0.0781 m`) `3.1 mm` above the `0.075 m` container rim.
  - **Radial Container Wrist Yaw (Stage 5B.1)**: Container 2×2 interior slots use `slot_spacing_m = 0.082 m` (`±0.041 m` offsets in `configs/planning_config.json`) paired with diagonal wrist yaw (`±45°`, computed from Stage 2 perceived container center via `GraspPlanner.compute_container_placement_yaw`) maintained through `transit`, `descend_to_place`, and `retreat`. This aligns the `±0.055 m` finger-housing opening axis along container diagonals (`min_wall_clearance = 12.9 mm`) instead of orthogonally toward the walls or adjacent cubes.

## Contact & Collision Safety Policy (`robotics/safety_monitor.py`)

Uses `TaskContactPolicy(active_target_body, allow_finger_target_contact, require_grasp_maintained)`:

- **Allowed during grasp/transport**: ONLY `left_finger` / `right_finger` ↔ `active_target_body` (`ALLOWED_GRASP`), plus non-robot physics contacts (`cube ↔ table`, `cube ↔ container`, `cube ↔ cube`) and static `link0 ↔ table`.
- **Strictly disallowed (`SAFETY_STOP`)**: `link1`–`link7` or `hand` touching cubes, fingers touching unrelated cubes, robot touching `table`/`container`/`floor`, or `SELF_COLLISION`.
- **Mid-air drop detection**: During lift and `MOVE_TO_TARGET`, `require_grasp_maintained=True` halts arm motion and holds the gripper state if finger grasp contacts drop to zero. During final surface touch-down (`DESCEND_TO_PLACE`), `require_grasp_maintained` is relaxed to `False` while preserving all collision checks.

## Measured Experimental Results (`scripts/run_pick_place_demo.py --headless`)

| Instruction | Status | Grasp Verified | Camera Placement Verified | Measured Error |
| --- | --- | --- | --- | --- |
| `"Pick up the red cube"` | `SUCCESS` | Yes (`0.0501 m`) | Lift verified (`z=0.201 m`) | N/A |
| `"Move the blue cube next to the green cube"` | `SUCCESS` | Yes | Yes | `0.73 cm` |
| `"Move the nearest object to the left"` | `SUCCESS` | Yes | Yes | `1.18 cm` |
| `"Place the red cube on top of the blue cube"` | `SUCCESS` | Yes | Yes | `xy=0.77 cm, z=0.14 cm` |
| `"Pick up the yellow cube and place it inside the container"` | `SUCCESS` | Yes | Yes | `xy=1.56 cm, z=1.00 cm` |
| `"Put all cubes inside the container"` | `SUCCESS` (`4/4`) | Yes (all 4) | Yes (all 4) | `1.56 – 2.08 cm` (`exec_2c779404`, 0 contacts) |

## Stage 5B.1 — Multi-Object Container Reliability & 3-Trial Validation

Three independent complete 4-cube trials (`"Put all cubes inside the container"`, full simulator reset + varied initial cube layouts, verified by Stage 2 camera perception and evaluated post-hoc against MuJoCo ground truth):

| Trial | Initial Layout | Completed | Safety Stops / Contact Events | Total Duration | Camera Errors (cm) | Ground Truth Inside `[0.38,0.58]×[0.18,0.38]` |
| --- | --- | --- | --- | --- | --- | --- |
| Trial 1 | Default scene layout | `4/4` (`SUCCESS`) | `0` / `0` | `14.47 s` | `2.13, 1.67, 1.55, 2.01` | `4/4` (`z = 0.035 m`) |
| Trial 2 | Perturbed tabletop positions | `4/4` (`SUCCESS`) | `0` / `0` | `14.48 s` | `2.13, 1.94, 1.49, 1.89` | `4/4` (`z = 0.035 m`) |
| Trial 3 | Swapped cube positions | `4/4` (`SUCCESS`) | `0` / `0` | `15.46 s` | `2.04, 1.66, 1.36, 1.85` | `4/4` (`z = 0.035 m`) |

## Known Limitations

- Multi-cube packing assumes at most 4 standard `0.05 m` cubes inside the `0.20 m × 0.20 m` container (larger counts cleanly return Stage 4 `INFEASIBLE`).
- Simulated contact monitoring relies on MuJoCo rigid-body contact distances (`dist <= 0.001 m`) rather than physical tactile force arrays.
- Camera-based verification can become inconclusive (`PARTIAL`) if a cube is fully occluded from the single `overview` camera viewpoint.
