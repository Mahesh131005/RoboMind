# Stage 1 — 3D Robotics Simulation Environment

## Overview

Stage 1 establishes the MuJoCo-based 3D manipulation environment for **RoboMind AI** using the official Google DeepMind Menagerie Franka Emika Panda model.

## Architecture

- **`assets/robots/franka_emika_panda/`**: Unmodified upstream Franka Panda MJCF (`panda.xml`), meshes (`assets/`), license (`LICENSE`), and documentation.
- **`assets/environments/robomind_scene.xml`**: Project-owned MJCF tabletop scene that includes the official `panda.xml`, overrides `meshdir` via `<compiler>`, and defines:
  - Manipulation table (`table`) with top surface at `z = 0.0` m (`1.30 m x 1.30 m`).
  - Four 5 cm dynamic cubes (`cube_red`, `cube_blue`, `cube_green`, `cube_yellow`) with `<freejoint/>`, 80 g mass, and damped contact parameters.
  - Static target container (`container`) centered at `(0.48, 0.28, 0.0)` m with `0.20 m x 0.20 m` interior and 4 non-overlapping walls.
  - Directional key/fill lighting and an `overview` camera framing the full robot arm, table, cubes, and container.
- **`configs/stage1_config.json`**: Stage 1 configuration pointing to `environments/robomind_scene.xml`, `robots/franka_emika_panda/panda.xml`, and camera `overview` (preserving `configs/default_config.json` for Stage 0 compatibility).
- **`simulation/model_loader.py`**: Asset verification, MJCF loading, dynamic joint/actuator/limit inspection, and official `home` keyframe initialization with finite-state checks.
- **`simulation/environment.py`**: `RoboMindEnvironment` for named lookups of cubes, container, table surface height, end-effector position, state snapshots, and environment reset.
- **`simulation/simulation_runner.py`**: `SimulationRunner` for physics stepping, limit-safe actuator control (`clamp` or strict validation), headless execution, and `mujoco.viewer.launch_passive` interactive viewing.

## Robot Joint & Actuator Reference (`panda.xml`)

| Index | Joint | Joint / Ctrl Range (rad) | Actuator | Home `qpos` (rad) |
| --- | --- | --- | --- | --- |
| 0 | `joint1` | `[-2.8973, 2.8973]` | `actuator1` | `0.0` |
| 1 | `joint2` | `[-1.7628, 1.7628]` | `actuator2` | `0.0` |
| 2 | `joint3` | `[-2.8973, 2.8973]` | `actuator3` | `0.0` |
| 3 | `joint4` | `[-3.0718, -0.0698]` | `actuator4` | `-1.57079` |
| 4 | `joint5` | `[-2.8973, 2.8973]` | `actuator5` | `0.0` |
| 5 | `joint6` | `[-0.0175, 3.7525]` | `actuator6` | `1.57079` |
| 6 | `joint7` | `[-2.8973, 2.8973]` | `actuator7` | `-0.7853` |
| 7 | `finger_joint1`, `finger_joint2` | `[0.0, 0.04]` m (slide) | `actuator8` (`[0, 255]`) | `0.04` m (`ctrl=255`) |

## Manual GUI Acceptance Test

1. Run `.\.venv\Scripts\python.exe scripts\run_simulation.py`.
2. Confirm the 3D window opens showing the Franka Panda robot in its `home` pose above the manipulation table, with the red, blue, green, and yellow cubes and the gray container clearly visible.
3. Left-drag to orbit, right-drag to pan, and scroll to zoom; press `[` / `]` to inspect the fixed `overview` camera.
4. Close the window and confirm the process exits cleanly with code `0`.
5. Run `.\.venv\Scripts\python.exe scripts\run_joint_motion_demo.py` and confirm `joint1` smoothly rotates and returns to `0.0` rad without contacting the table or objects.

## Known Limitations (Stage 1 Scope)

- No inverse kinematics, trajectory planning, object grasping, perception, or language grounding is implemented yet (planned for Stages 2+).
- `configs/default_config.json` remains unchanged to preserve Stage 0 configuration tests; Stage 1 loads `configs/stage1_config.json` by default via `load_stage1_config()`.
