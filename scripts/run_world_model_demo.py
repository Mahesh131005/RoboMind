"""Stage 6 Predictive World Model Demo (Perception -> NLU -> Plan -> Learned Rollout Preview)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs import PathConfig, configure_logging
from language import CommandService, ParseStatus
from perception import MuJoCoCamera, SceneUnderstanding, load_perception_settings
from planning import PlanningConfig, PlanningStatus, RobotPlanningState, create_plan
from robotics import read_robot_state
from simulation import SimulationRunner, load_stage1_config
from world_model import (
    OfflineSimulatorStateReader,
    PlanningWorldModelAdapter,
    RuntimeObservationEncoder,
    WorldModelPredictor,
    save_prediction_comparison_image,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Stage 6 world-model prediction preview (no execution).")
    parser.add_argument(
        "--instruction",
        type=str,
        default="Pick up the red cube and place it next to the blue cube",
        help="Natural-language instruction to plan and predict.",
    )
    parser.add_argument("--device", type=str, default="auto", help="Device ('auto', 'cuda', or 'cpu').")
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default=None,
        help="World model checkpoint directory (defaults to artifacts/stage6/checkpoints).",
    )
    parser.add_argument(
        "--compare-rollout",
        action="store_true",
        help="Optional offline evaluation comparison against MuJoCo physics rollout (separate from runtime input).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    sim_cfg = load_stage1_config(root_dir=PROJECT_ROOT)
    configure_logging(sim_cfg.logging, paths=sim_cfg.paths)

    runner = SimulationRunner(config=sim_cfg)
    runner.run_headless(num_steps=100)

    _, _, perc_payload = load_perception_settings(PROJECT_ROOT / "configs" / "perception_config.json")
    cam_cfg = perc_payload.get("camera", {})
    camera = MuJoCoCamera(
        runner.model,
        runner.data,
        camera_name=str(cam_cfg.get("camera_name", "overview")),
        width=int(cam_cfg.get("width", 640)),
        height=int(cam_cfg.get("height", 480)),
    )
    scene_model = SceneUnderstanding(config_path=PROJECT_ROOT / "configs" / "perception_config.json")

    try:
        # 1-3. Camera observation + Stage 2 perception + Stage 5A RobotState (NO ground truth cube access!)
        cam_obs = camera.capture_observation()
        scene_obs = scene_model.detect_scene(
            cam_obs.rgb, cam_obs.depth, cam_obs.camera_params, cam_obs.timestamp
        )
        robot_state = read_robot_state(runner.model, runner.data)
        runtime_encoder = RuntimeObservationEncoder()
        world_state = runtime_encoder.encode_world_state(scene_obs, robot_state)

        # 4-5. Stage 3 NLU + Stage 4 Plan
        cmd = CommandService(config_path=PROJECT_ROOT / "configs" / "language_config.json")
        parse_res = cmd.process_instruction(args.instruction, scene_observation=scene_obs)
        if parse_res.status != ParseStatus.SUCCESS:
            print(parse_res.to_json(indent=2))
            return 1

        plan_cfg = PlanningConfig.from_json(PROJECT_ROOT / "configs" / "planning_config.json")
        plan = create_plan(
            parse_res,
            scene_obs,
            RobotPlanningState(
                tuple(float(v) for v in robot_state.end_effector_position),  # type: ignore[arg-type]
                camera_params=cam_obs.camera_params,
            ),
            plan_cfg,
        )
        if plan.status != PlanningStatus.SUCCESS or not plan.tasks:
            print(plan.to_json(indent=2))
            return 1

        # 6-8. Load trained Stage 6 predictor and evaluate planned candidate without executing on real robot
        ckpt_dir = (
            Path(args.checkpoint_dir)
            if args.checkpoint_dir is not None
            else PathConfig().root_dir / "artifacts" / "stage6" / "checkpoints"
        )
        predictor = WorldModelPredictor.from_checkpoint_dir(ckpt_dir, device=args.device, robot_model=runner.model)
        adapter = PlanningWorldModelAdapter(predictor=predictor, robot_model=runner.model)

        actions = adapter.task_to_robot_actions(world_state, plan.tasks[0])
        one_step_res = predictor.predict(world_state, actions[0], prediction_horizon=0.10)
        cand_eval = adapter.evaluate_task_candidate(world_state, plan, task_index=0)

        actual_future_ws = None
        if args.compare_rollout and cand_eval.step_predictions and cand_eval.step_predictions[-1].predicted_state is not None:
            # Isolated offline comparison only: execute the actions in simulation to measure actual physics error.
            from robotics.robot_controller import RobotController
            from robotics.gripper_controller import GripperController
            from robotics.safety_monitor import SafetyMonitor
            import mujoco

            off_reader = OfflineSimulatorStateReader(runner.model)
            ctrl = RobotController(runner.model, runner.data, safety_monitor=SafetyMonitor(runner.model))
            grip = GripperController(runner.model, runner.data)
            for act in actions:
                grip.set_gripper_width(act.target_gripper_width, wait=False)
                for _ in range(50):
                    ctrl.set_arm_targets(act.target_joint_positions)
                    mujoco.mj_step(runner.model, runner.data)
            actual_future_ws = off_reader.read_world_state(runner.data)

        out_dir = PathConfig().root_dir / "artifacts" / "stage6"
        final_pred_state = cand_eval.step_predictions[-1].predicted_state if cand_eval.step_predictions else one_step_res.predicted_state
        img_path = None
        if final_pred_state is not None:
            img_path = save_prediction_comparison_image(
                out_dir / "prediction_preview.png",
                rgb=cam_obs.rgb,
                camera_params=cam_obs.camera_params,
                initial_state=world_state,
                predicted_state=final_pred_state,
                actual_future_state=actual_future_ws,
            )

        report = {
            "notice": "PREDICTED FUTURE STATE ONLY — actions were NOT executed on the robot during normal inference.",
            "instruction": args.instruction,
            "observation_source": world_state.observation_source,
            "one_step_prediction": one_step_res.to_dict(),
            "candidate_rollout_summary": cand_eval.to_dict(),
            "visualization_path": str(img_path) if img_path is not None else None,
        }
        report_path = out_dir / "latest_demo_prediction.json"
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
        return 0
    finally:
        camera.close()


if __name__ == "__main__":
    raise SystemExit(main())
