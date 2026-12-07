"""Run Stage 2 camera-based perception demo on the RoboMind tabletop scene."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs import configure_logging
from perception import (
    MuJoCoCamera,
    SceneUnderstanding,
    annotate_scene,
    load_perception_settings,
    save_stage2_artifacts,
)
from simulation import SimulationRunner, load_stage1_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Capture MuJoCo RGB-D frame, detect objects, localize in 3D, and save outputs."
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display the annotated image in an OpenCV window.",
    )
    parser.add_argument(
        "--settle-steps",
        type=int,
        default=100,
        help="Number of physics steps to let cubes settle before capture (default: 100).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    sim_config = load_stage1_config(root_dir=PROJECT_ROOT)
    configure_logging(sim_config.logging, paths=sim_config.paths)

    _, _, perception_payload = load_perception_settings(
        PROJECT_ROOT / "configs" / "perception_config.json"
    )
    cam_cfg = perception_payload.get("camera", {})
    camera_name = str(cam_cfg.get("camera_name", "overview"))
    width = int(cam_cfg.get("width", 640))
    height = int(cam_cfg.get("height", 480))

    # 1-3. Load simulation, initialize robot at home, and let cubes settle.
    runner = SimulationRunner(config=sim_config)
    runner.run_headless(num_steps=max(1, args.settle_steps))

    # 4. Capture synchronized RGB and metric depth from MuJoCo camera.
    with MuJoCoCamera(
        runner.model,
        runner.data,
        camera_name=camera_name,
        width=width,
        height=height,
    ) as camera:
        cam_obs = camera.capture_observation()

    # 5-6. Run camera-only perception (no simulator ground-truth inputs).
    scene_model = SceneUnderstanding(config_path=PROJECT_ROOT / "configs" / "perception_config.json")
    scene_obs = scene_model.detect_scene(
        rgb=cam_obs.rgb,
        depth=cam_obs.depth,
        camera_parameters=cam_obs.camera_params,
        timestamp=cam_obs.timestamp,
    )

    # 7-9. Annotate, print summary, and save artifacts.
    annotated_rgb = annotate_scene(cam_obs.rgb, scene_obs)
    saved_paths = save_stage2_artifacts(
        rgb=cam_obs.rgb,
        depth_m=cam_obs.depth,
        annotated_rgb=annotated_rgb,
        observation=scene_obs,
        output_dir=PROJECT_ROOT / "artifacts" / "stage2",
    )

    print(scene_model.get_scene_summary(scene_obs))
    print("\nSaved Stage 2 artifacts:")
    for key, path in saved_paths.items():
        print(f"  {key:<20s}: {path}")

    # Separate ground-truth evaluation (read-only comparison, never fed to perception).
    print("\nGround-Truth Localization Evaluation:")
    cube_xy_errors: list[float] = []
    for gt_name, gt_state in runner.env.get_all_cube_states().items():
        color_key = gt_name.replace("cube_", "").upper()
        det = scene_model.find_object(color_key, scene_obs)
        if det is None:
            print(f"  {gt_name:<12s}: NOT DETECTED")
            continue
        est = np.array(det.position_world)
        gt = gt_state.position
        xy_err = float(np.linalg.norm(est[:2] - gt[:2]))
        xyz_err = float(np.linalg.norm(est - gt))
        cube_xy_errors.append(xy_err)
        print(
            f"  {gt_name:<12s}: est=({est[0]:6.3f}, {est[1]:6.3f}, {est[2]:6.3f}) | "
            f"gt=({gt[0]:6.3f}, {gt[1]:6.3f}, {gt[2]:6.3f}) | "
            f"xy_err={xy_err * 100:.2f} cm | xyz_err={xyz_err * 100:.2f} cm"
        )
    if cube_xy_errors:
        print(f"  Mean cube XY error: {float(np.mean(cube_xy_errors)) * 100:.2f} cm")

    container_det = scene_model.find_object("CONTAINER", scene_obs)
    gt_cont = runner.env.get_container_state().position
    if container_det is not None:
        est_c = np.array(container_det.position_world)
        c_xy_err = float(np.linalg.norm(est_c[:2] - gt_cont[:2]))
        print(
            f"  {'container':<12s}: est=({est_c[0]:6.3f}, {est_c[1]:6.3f}, {est_c[2]:6.3f}) | "
            f"gt=({gt_cont[0]:6.3f}, {gt_cont[1]:6.3f}, {gt_cont[2]:6.3f}) | "
            f"xy_err={c_xy_err * 100:.2f} cm"
        )

    if args.show:
        cv2.imshow("RoboMind AI - Stage 2 Perception", cv2.cvtColor(annotated_rgb, cv2.COLOR_RGB2BGR))
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
