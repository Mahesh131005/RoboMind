"""Run Stage 3 Natural Language Understanding demo grounded in Stage 2 perception."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs import configure_logging
from language import CommandService, ParseStatus
from perception import MuJoCoCamera, SceneUnderstanding, load_perception_settings
from perception.scene_understanding import SceneObservation
from simulation import SimulationRunner, load_stage1_config


def capture_live_scene_observation(settle_steps: int = 100) -> tuple[SceneUnderstanding, SceneObservation]:
    """Load simulation at home, settle physics, and capture a Stage 2 SceneObservation.

    Note: The robot is never actuated during Stage 3 language understanding.
    """
    sim_config = load_stage1_config(root_dir=PROJECT_ROOT)
    configure_logging(sim_config.logging, paths=sim_config.paths)

    _, _, perception_payload = load_perception_settings(
        PROJECT_ROOT / "configs" / "perception_config.json"
    )
    cam_cfg = perception_payload.get("camera", {})
    camera_name = str(cam_cfg.get("camera_name", "overview"))
    width = int(cam_cfg.get("width", 640))
    height = int(cam_cfg.get("height", 480))

    runner = SimulationRunner(config=sim_config)
    runner.run_headless(num_steps=max(1, settle_steps))

    with MuJoCoCamera(
        runner.model,
        runner.data,
        camera_name=camera_name,
        width=width,
        height=height,
    ) as camera:
        cam_obs = camera.capture_observation()

    scene_model = SceneUnderstanding(config_path=PROJECT_ROOT / "configs" / "perception_config.json")
    scene_obs = scene_model.detect_scene(
        rgb=cam_obs.rgb,
        depth=cam_obs.depth,
        camera_parameters=cam_obs.camera_params,
        timestamp=cam_obs.timestamp,
    )
    return scene_model, scene_obs


def _handle_instruction(
    service: CommandService,
    instruction: str,
    scene_obs: SceneObservation,
) -> None:
    result = service.process_instruction(instruction, scene_observation=scene_obs)
    print(result.to_json(indent=2))
    if result.status != ParseStatus.SUCCESS:
        if result.clarification_message:
            print(f"\nClarification needed: {result.clarification_message}")
        elif result.error_message:
            print(f"\nError ({result.status.value}): {result.error_message}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Parse natural-language instructions and resolve against MuJoCo RGB-D perception."
    )
    parser.add_argument(
        "--instruction",
        type=str,
        default=None,
        help="Single instruction to process. Omit for interactive mode.",
    )
    parser.add_argument(
        "--settle-steps",
        type=int,
        default=100,
        help="Physics settle steps before camera capture (default: 100).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    scene_model, scene_obs = capture_live_scene_observation(settle_steps=args.settle_steps)
    service = CommandService(config_path=PROJECT_ROOT / "configs" / "language_config.json")

    print(scene_model.get_scene_summary(scene_obs))
    print("-" * 60)

    if args.instruction is not None:
        _handle_instruction(service, args.instruction, scene_obs)
        return 0

    print("RoboMind AI Stage 3 Interactive Language Demo (type 'quit' or 'exit' to stop)")
    while True:
        try:
            user_text = input("\nInstruction> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting interactive language demo.")
            break

        if not user_text:
            continue
        if user_text.lower() in {"quit", "exit", "q"}:
            print("Exiting interactive language demo.")
            break

        _handle_instruction(service, user_text, scene_obs)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
