# Stage 4 — Intelligent Task Planning and Spatial Reasoning

## Overview

Stage 4 bridges Stage 3 `CommandIntent` / `ParseResult` and Stage 2 `SceneObservation` into executable, validated, non-executing `ActionPlan` structures. It selects target objects using perception-estimated coordinates, resolves camera/robot/world coordinate frames, computes collision-free tabletop and container placements, builds ordered manipulation primitive sequences, and verifies geometric feasibility.

> **Important Scope Boundary:** Stage 4 performs **geometric planning only**. It does **not** solve inverse kinematics, generate joint trajectories, or command MuJoCo actuators. Every `ActionPlan` explicitly marks `ik_reachability = "NOT_YET_VERIFIED"`, which will be checked and executed in Stage 5.

## Architecture

```text
Stage 3 ParseResult + Stage 2 SceneObservation + RobotPlanningState
        │
        ▼
ObjectSelector (planning/object_selector.py)
  ├── Excludes static container from movable subject candidates
  └── EXACT / NEAREST / FARTHEST / ALL (3D Euclidean distance from EE pose)
        │
        ▼
SpatialReasoning & PlacementPlanner (planning/spatial_reasoning.py, placement_planner.py)
  ├── Frame transforms: OVERVIEW_CAMERA (cam_xmat XY proj), ROBOT_BASE, WORLD
  ├── NEXT_TO, LEFT_OF, RIGHT_OF, FRONT_OF, BEHIND, ON, RELATIVE_POSITION
  └── ContainerSlotAllocator (0.20 m x 0.20 m interior, floor z = 0.010 m, 2x2 grid)
        │
        ▼
TaskPlanner (planning/task_planner.py)
  ├── PICK_UP: 4 primitives (APPROACH -> DESCEND -> CLOSE -> LIFT)
  └── MOVE_OBJECT: 9 primitives (... -> MOVE_TO_TARGET -> DESCEND_TO_PLACE -> OPEN -> RETREAT -> VERIFY)
        │
        ▼
FeasibilityChecker (planning/constraints.py)
  ├── Workspace bounds, finite coords, collision-free checks, stacking support, container fit
  └── Explicit check: ik_reachability = NOT_YET_VERIFIED
        │
        ▼
ActionPlan (planning/schemas.py) -> JSON output (artifacts/stage4/latest_plan.json)
```

## Coordinate-Frame Conventions

- **`OVERVIEW_CAMERA`** *(default for unqualified directions)*: Projects MuJoCo `data.cam_xmat[:, 0]` (`+X_right`) and `-data.cam_xmat[:, 2]` (`-Z_forward`) onto the horizontal tabletop (`Z = 0`) and normalizes them (`right_xy ≈ [0.655, 0.756, 0]`, `forward_xy ≈ [-0.756, 0.655, 0]`).
- **`ROBOT_BASE`**: Transforms Panda `link0` `+X` (forward) and `-Y` (right) into horizontal world unit vectors.
- **`WORLD`**: Uses global `+X` (forward), `-Y` (right), `+Y` (left), `+Z` (up).

## Container Geometry & Multi-Object Slot Allocation

From `assets/environments/robomind_scene.xml` and `configs/planning_config.json`:

- Container interior: `0.20 m x 0.20 m` centered at perceived `(x, y)` with authoritative interior floor `z = 0.010 m` (rather than the camera-perceived outer wall mid-height `z = 0.0375 m`).
- `ContainerSlotAllocator` generates a `2 x 2` grid (`slot_spacing = 0.090 m`, `wall_clearance = 0.010 m`, `cube_size = 0.050 m`), reserving each slot (`z = 0.035 m`) sequentially across `"Put all cubes inside the container."` and reporting `INFEASIBLE` if capacity is exceeded.

## Known Limitations

- `ik_reachability` is explicitly `NOT_YET_VERIFIED`; conservative radial reach (`[0.22, 0.85] m`) does not guarantee collision-free 7-DoF arm IK paths.
- Uses axis-aligned 2D footprints (`BoundingBox2D`) rather than full swept-volume 3D arm collision checking (planned for Stage 5).
- No robot actuator commands or simulation execution occur in Stage 4.
