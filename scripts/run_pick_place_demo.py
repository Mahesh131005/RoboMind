"""End-to-end Stage 5B Pick-and-Place Demonstration (Perception -> NLU -> Plan -> Execute)."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import mujoco
import mujoco.viewer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs import configure_logging
from language import CommandService, ParseStatus
from perception import MuJoCoCamera, SceneUnderstanding, load_perception_settings
from planning import PlanningConfig, PlanningStatus, RobotPlanningState, create_plan
from robotics import ManipulationService, PlanExecutor, read_robot_state
from simulation import SimulationRunner, load_stage1_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Execute a natural-language robotic manipulation task in MuJoCo."
    )
    parser.add_argument(
        "--instruction",
        type=str,
        default="Pick up the red cube",
        help="Natural-language manipulation instruction.",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run headlessly without opening the interactive MuJoCo viewer.",
    )
    parser.add_argument(
        "--auto-close",
        action="store_true",
        help="Close the interactive viewer automatically when execution finishes.",
    )
    parser.add_argument(
        "--settle-steps",
        type=int,
        default=100,
        help="Initial physics settle steps before camera capture (default: 100).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    sim_cfg = load_stage1_config(root_dir=PROJECT_ROOT)
    configure_logging(sim_cfg.logging, paths=sim_cfg.paths)

    _, _, perc_payload = load_perception_settings(PROJECT_ROOT / "configs" / "perception_config.json")
    cam_cfg = perc_payload.get("camera", {})
    cam_name = str(cam_cfg.get("camera_name", "overview"))
    cam_w = int(cam_cfg.get("width", 640))
    cam_h = int(cam_cfg.get("height", 480))

    # 1-2. Load simulation at home and let objects settle.
    runner = SimulationRunner(config=sim_cfg)
    runner.run_headless(num_steps=max(1, args.settle_steps))

    camera = MuJoCoCamera(runner.model, runner.data, camera_name=cam_name, width=cam_w, height=cam_h)
    scene_model = SceneUnderstanding(config_path=PROJECT_ROOT / "configs" / "perception_config.json")
    manip_service = ManipulationService(
        runner.model,
        runner.data,
        camera=camera,
        scene_understanding=scene_model,
        config_path=PROJECT_ROOT / "configs" / "robotics_config.json",
    )
    executor = PlanExecutor(manip_service)

    try:
        # 3-4. Capture RGB-D observation and run Stage 2 perception.
        cam_obs = camera.capture_observation()
        scene_obs = scene_model.detect_scene(
            cam_obs.rgb, cam_obs.depth, cam_obs.camera_params, cam_obs.timestamp
        )

        # 5. Parse natural-language instruction (Stage 3).
        cmd_service = CommandService(config_path=PROJECT_ROOT / "configs" / "language_config.json")
        parse_res = cmd_service.process_instruction(args.instruction, scene_observation=scene_obs)
        if parse_res.status != ParseStatus.SUCCESS:
            print(parse_res.to_json(indent=2))
            return 1

        # 6-7. Generate and validate Stage 4 ActionPlan.
        ee_pos = read_robot_state(runner.model, runner.data).end_effector_position
        plan_cfg = PlanningConfig.from_json(PROJECT_ROOT / "configs" / "planning_config.json")
        plan = create_plan(
            parse_result=parse_res,
            scene_observation=scene_obs,
            robot_state=RobotPlanningState(
                end_effector_position=(float(ee_pos[0]), float(ee_pos[1]), float(ee_pos[2])),
                camera_params=cam_obs.camera_params,
            ),
            environment_config=plan_cfg,
        )
        if plan.status != PlanningStatus.SUCCESS:
            print(plan.to_json(indent=2))
            return 1

        valid, err_msg = executor.validate_plan(plan)
        if not valid:
            print(f"Plan validation failed: {err_msg}")
            return 1

        # 8-12. Execute plan (headless or interactive viewer) and save execution report.
        if args.headless:
            exec_res = executor.execute_plan(
                plan,
                initial_observation=scene_obs,
                realtime=False,
                save_log=True,
                log_dir=PROJECT_ROOT / "artifacts" / "stage5b",
            )
            print(exec_res.to_json(indent=2))
            return 0 if exec_res.success else 1

        exec_res = None
        try:
            with mujoco.viewer.launch_passive(runner.model, runner.data) as viewer:
                with viewer.lock():
                    viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
                    viewer.cam.lookat[:] = [0.35, 0.02, 0.30]
                    viewer.cam.distance = 1.97
                    viewer.cam.azimuth = -40.9
                    viewer.cam.elevation = -24.6

                def sync_step(step_idx: int, _data: mujoco.MjData) -> None:
                    if step_idx % 5 == 0:
                        viewer.sync()

                exec_res = executor.execute_plan(
                    plan,
                    initial_observation=scene_obs,
                    step_callback=sync_step,
                    cancel_check=lambda: not viewer.is_running(),
                    realtime=True,
                    save_log=True,
                    log_dir=PROJECT_ROOT / "artifacts" / "stage5b",
                )
                print(exec_res.to_json(indent=2))

                if not args.auto_close:
                    while viewer.is_running():
                        mujoco.mj_step(runner.model, runner.data)
                        viewer.sync()
                        time.sleep(runner.timestep)
        except KeyboardInterrupt:
            print("\nPick-and-place demo interrupted by user.")

        return 0 if (exec_res is not None and exec_res.success) else 1
    finally:
        manip_service.close()
        camera.close()


if __name__ == "__main__":
    raise SystemExit(main())
