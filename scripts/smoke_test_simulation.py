"""Headless smoke test and diagnostic report for Stage 1 RoboMind AI simulation."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs import configure_logging
from simulation import SimulationRunner, load_stage1_config


def run_smoke_test() -> int:
    config = load_stage1_config(root_dir=PROJECT_ROOT)
    configure_logging(config.logging, paths=config.paths)

    runner = SimulationRunner(config=config)
    env = runner.env
    robot = env.robot

    print("=== RoboMind AI Stage 1 Simulation Smoke Test ===")
    print(f"Scene file   : {env.scene_path}")
    print(f"Timestep     : {runner.timestep:.4f} s")
    print(f"nq / nv / nu : {env.model.nq} / {env.model.nv} / {env.model.nu}")
    print(f"Table top Z  : {env.get_table_top_z():.4f} m")
    print(f"Hand pos     : {np.round(env.get_end_effector_position(), 4)}")
    print(f"Home key id  : {robot.home_keyframe_id}")

    print("\nArm Joints & Actuator Limits:")
    for name, jlim, clim, hq in zip(
        robot.arm_joint_names,
        robot.arm_joint_limits,
        robot.arm_ctrl_ranges,
        robot.home_arm_qpos,
    ):
        print(
            f"  {name:<10s} | joint_range=[{jlim[0]:7.4f}, {jlim[1]:7.4f}] | "
            f"ctrl_range=[{clim[0]:7.4f}, {clim[1]:7.4f}] | home={hq:7.4f}"
        )

    print(
        f"  {robot.gripper_actuator_name:<10s} | "
        f"ctrl_range=[{robot.gripper_ctrl_range[0]:7.1f}, {robot.gripper_ctrl_range[1]:7.1f}]"
    )

    # 1. Step simulation headlessly and verify stability
    state = runner.run_headless(num_steps=500)
    assert state.is_finite, "Simulation state contains non-finite values"

    print("\nScene Objects after 500 headless steps:")
    for cube_name, cube_state in state.cubes.items():
        print(f"  {cube_name:<12s}: pos={np.round(cube_state.position, 4)}")
    print(f"  {state.container.name:<12s}: pos={np.round(state.container.position, 4)}")

    # 2. Drop test on red cube to verify gravity and tabletop collision
    table_top_z = env.get_table_top_z()
    env.set_cube_pose("cube_red", (0.44, -0.20, table_top_z + 0.25))
    start_z = env.get_cube_state("cube_red").position[2]
    runner.step_for_duration(1.0)
    end_z = env.get_cube_state("cube_red").position[2]
    print(f"\nGravity drop check (cube_red): start_z={start_z:.4f} m -> settled_z={end_z:.4f} m")
    assert end_z < start_z, "Cube did not fall under gravity"
    assert abs(end_z - (table_top_z + 0.025)) < 0.005, "Cube did not settle on tabletop"

    # 3. Reset check
    reset_state = runner.reset()
    assert reset_state.step_count == 0
    assert np.allclose(reset_state.arm_qpos, robot.home_arm_qpos, atol=1e-4)
    print("Reset check  : PASSED")
    print("\nSmoke test PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(run_smoke_test())
