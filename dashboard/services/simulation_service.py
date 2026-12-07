"""Session-isolated MuJoCo simulation, perception, planning, and manipulation lifecycle."""

from __future__ import annotations

import logging
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from configs import PathConfig
from language import CommandService, ParseResult
from perception import (
    CameraObservation,
    MuJoCoCamera,
    SceneObservation,
    SceneUnderstanding,
    annotate_scene,
    render_depth_colormap,
    save_stage2_artifacts,
)
from planning import ActionPlan, PlanningConfig, RobotPlanningState, create_plan
from planning.model_based_planner import ModelBasedPlanResult, ModelBasedPlanner
from robotics import ManipulationService, PlanExecutionResult, PlanExecutor, read_robot_state
from robotics.decision_execution_service import DecisionExecutionReport, DecisionExecutionService
from simulation import SimulationRunner, SimulationState, load_stage1_config

logger = logging.getLogger("robomind.dashboard.simulation")

SUPPORTED_CAMERA_VIEWS: dict[str, dict[str, Any]] = {
    "overview": {
        "label": "Overview Camera (Calibrated RGB-D)",
        "type": "mjcf",
        "camera_name": "overview",
    },
    "top_down": {
        "label": "Top-Down Workspace View (Snapshot Preset)",
        "type": "free",
        "lookat": [0.50, 0.0, 0.04],
        "distance": 1.15,
        "azimuth": 90.0,
        "elevation": -86.0,
    },
    "side_profile": {
        "label": "Side Profile View (Snapshot Preset)",
        "type": "free",
        "lookat": [0.46, 0.0, 0.22],
        "distance": 1.35,
        "azimuth": 90.0,
        "elevation": -18.0,
    },
    "gripper_focus": {
        "label": "Manipulator & Cubes Close-Up (Snapshot Preset)",
        "type": "free",
        "lookat": [0.52, -0.04, 0.06],
        "distance": 0.78,
        "azimuth": 135.0,
        "elevation": -32.0,
    },
}


@dataclass
class PreviewBundle:
    """Preview snapshot produced before explicit user execution."""

    instruction: str
    mode: str
    parse_result: ParseResult
    baseline_plan: ActionPlan | None = None
    model_based_result: ModelBasedPlanResult | None = None
    planning_time_ms: float = 0.0
    created_at: float = field(default_factory=time.time)


class SessionSimulationContext:
    """Owns one isolated MuJoCo simulation instance, renderers, lock, and snapshots.

    This object lives strictly inside the session registry on the server process — never
    serialized into ordinary Streamlit JSON session-state fields.
    """

    def __init__(
        self,
        session_id: str,
        shared_predictor: Any | None = None,
        root_dir: Path | None = None,
    ) -> None:
        self.session_id = session_id
        self.paths = PathConfig(root_dir=root_dir or PathConfig().root_dir)
        self.lock = threading.RLock()
        self.is_busy = False
        self.last_error: str | None = None

        self.sim_cfg = load_stage1_config(root_dir=self.paths.root_dir)
        self.runner = SimulationRunner(config=self.sim_cfg)
        self.runner.reset()
        self.runner.run_headless(num_steps=40)

        self.planning_cfg = PlanningConfig.from_json(self.paths.configs_dir / "planning_config.json")
        self.command_service = CommandService(config_path=self.paths.configs_dir / "language_config.json")
        self.scene_understanding = SceneUnderstanding(config_path=self.paths.configs_dir / "perception_config.json")

        self._shared_predictor = shared_predictor
        self._planner: ModelBasedPlanner | None = None

        # Cached snapshot & UI state (lightweight, session-private)
        self.selected_camera_view: str = "overview"
        self.frame_capture_mode: str = "Recently Captured Snapshot"
        self.last_captured_sim_time_s: float = float(self.runner.simulation_time)
        self.last_captured_wall_time: float = time.time()

        self.latest_display_rgb: np.ndarray | None = None
        self.latest_cam_obs: CameraObservation | None = None
        self.latest_depth_rgb: np.ndarray | None = None
        self.latest_annotated_rgb: np.ndarray | None = None
        self.latest_scene_obs: SceneObservation | None = None
        self.latest_preview: PreviewBundle | None = None
        self.latest_execution: dict[str, Any] | None = None
        self.last_instruction: str = "Move the red cube next to the blue cube"
        self.last_planning_mode: str = "Model-Based (Stage 7)"

    def _create_overview_camera(self) -> MuJoCoCamera:
        # Always bind MuJoCo Renderer to the active caller thread (Windows WGL requirement).
        return MuJoCoCamera(
            self.runner.model,
            self.runner.data,
            camera_name="overview",
            width=640,
            height=480,
        )

    def _create_manipulation_service(self, cam: MuJoCoCamera) -> ManipulationService:
        return ManipulationService(
            model=self.runner.model,
            data=self.runner.data,
            camera=cam,
            scene_understanding=self.scene_understanding,
            config_path=self.paths.configs_dir / "robotics_config.json",
        )

    def _ensure_planner(self) -> ModelBasedPlanner:
        if self._planner is None:
            self._planner = ModelBasedPlanner(
                robot_model=self.runner.model,
                predictor=self._shared_predictor,
                stage7_config_path=self.paths.configs_dir / "stage7_config.json",
                planning_config_path=self.paths.configs_dir / "planning_config.json",
                language_config_path=self.paths.configs_dir / "language_config.json",
            )
            if self._shared_predictor is None:
                self._shared_predictor = self._planner.predictor
        return self._planner

    def close(self) -> None:
        """Release cached planner references cleanly on session close."""
        with self.lock:
            self._planner = None

    def capture_camera_view(self, camera_view: str = "overview") -> np.ndarray:
        """Render a fresh offscreen RGB snapshot on the active caller thread."""
        with self.lock:
            if camera_view not in SUPPORTED_CAMERA_VIEWS:
                camera_view = "overview"
            spec = SUPPORTED_CAMERA_VIEWS[camera_view]
            mujoco.mj_forward(self.runner.model, self.runner.data)
            if spec["type"] == "mjcf":
                cam = self._create_overview_camera()
                try:
                    cam_obs = cam.capture_observation()
                finally:
                    cam.close()
                rgb = cam_obs.rgb.copy()
                self.latest_cam_obs = cam_obs
            else:
                renderer = mujoco.Renderer(self.runner.model, height=480, width=640)
                try:
                    mjv_cam = mujoco.MjvCamera()
                    mjv_cam.type = mujoco.mjtCamera.mjCAMERA_FREE
                    mjv_cam.lookat[:] = spec["lookat"]
                    mjv_cam.distance = float(spec["distance"])
                    mjv_cam.azimuth = float(spec["azimuth"])
                    mjv_cam.elevation = float(spec["elevation"])
                    renderer.update_scene(self.runner.data, camera=mjv_cam)
                    rgb = np.asarray(renderer.render(), dtype=np.uint8).copy()
                finally:
                    renderer.close()

            self.selected_camera_view = camera_view
            self.latest_display_rgb = rgb
            self.frame_capture_mode = "Recently Captured Snapshot"
            self.last_captured_sim_time_s = float(self.runner.simulation_time)
            self.last_captured_wall_time = time.time()
            return rgb

    def refresh_perception(self, save_artifacts: bool = False) -> SceneObservation:
        """Capture calibrated overview RGB-D frame and invoke Stage 2 perception pipeline."""
        with self.lock:
            mujoco.mj_forward(self.runner.model, self.runner.data)
            cam = self._create_overview_camera()
            try:
                cam_obs = cam.capture_observation()
            finally:
                cam.close()
            scene_obs = self.scene_understanding.detect_scene(
                cam_obs.rgb,
                cam_obs.depth,
                cam_obs.camera_params,
                cam_obs.timestamp,
            )
            depth_rgb = render_depth_colormap(cam_obs.depth)
            annotated_rgb = annotate_scene(cam_obs.rgb, scene_obs)

            self.latest_cam_obs = cam_obs
            self.latest_scene_obs = scene_obs
            self.latest_depth_rgb = depth_rgb
            self.latest_annotated_rgb = annotated_rgb
            if self.selected_camera_view == "overview":
                self.latest_display_rgb = cam_obs.rgb.copy()
            self.last_captured_sim_time_s = float(self.runner.simulation_time)
            self.last_captured_wall_time = time.time()
            self.frame_capture_mode = "Recently Captured Snapshot"

            if save_artifacts:
                out_dir = self.paths.root_dir / "artifacts" / "stage8" / "perception"
                save_stage2_artifacts(
                    rgb=cam_obs.rgb,
                    depth_m=cam_obs.depth,
                    annotated_rgb=annotated_rgb,
                    observation=scene_obs,
                    output_dir=out_dir,
                )
            return scene_obs

    def reset_simulation(self) -> SimulationState:
        """Safely reset MuJoCo state to home keyframe and clear stale plan previews."""
        with self.lock:
            self.is_busy = True
            self.last_error = None
            try:
                self.runner.env.reset()
                st = self.runner.run_headless(num_steps=40)
                self.latest_preview = None
                self.refresh_perception(save_artifacts=False)
                if self.selected_camera_view != "overview":
                    self.capture_camera_view(self.selected_camera_view)
                return st
            except Exception as exc:
                self.last_error = f"Reset failed: {exc}"
                raise
            finally:
                self.is_busy = False

    def move_to_safe_home(self) -> dict[str, Any]:
        """Move robot arm smoothly to safe home configuration using Stage 5B kinematics."""
        with self.lock:
            self.is_busy = True
            self.last_error = None
            cam: MuJoCoCamera | None = None
            manip: ManipulationService | None = None
            try:
                cam = self._create_overview_camera()
                manip = self._create_manipulation_service(cam)
                res = manip._move_home_for_observation()
                manip.close()
                manip = None
                cam.close()
                cam = None
                self.refresh_perception(save_artifacts=False)
                if self.selected_camera_view != "overview":
                    self.capture_camera_view(self.selected_camera_view)
                return {
                    "success": bool(res.success),
                    "status": res.status,
                    "final_position": [round(float(v), 4) for v in res.final_position],
                    "position_error_m": round(float(res.position_error_m), 5),
                }
            except Exception as exc:
                self.last_error = f"Home motion failed: {exc}"
                raise
            finally:
                if manip is not None:
                    manip.close()
                if cam is not None:
                    cam.close()
                self.is_busy = False

    def get_robot_and_sim_summary(self) -> dict[str, Any]:
        """Return safe read-only summary of robot joints, EE pose, and sim clock."""
        with self.lock:
            sim_state = self.runner.env.get_state()
            rstate = read_robot_state(self.runner.model, self.runner.data)
            return {
                "session_id": self.session_id,
                "simulation_time_s": round(float(sim_state.time), 3),
                "step_count": int(sim_state.step_count),
                "is_finite": bool(sim_state.is_finite),
                "arm_qpos_rad": [round(float(v), 4) for v in rstate.joint_positions],
                "gripper_width_m": round(float(np.sum(rstate.gripper_state)), 4),
                "end_effector_xyz": [round(float(v), 4) for v in rstate.end_effector_position],
                "cube_count": len(sim_state.cubes),
                "camera_view": self.selected_camera_view,
                "frame_capture_mode": self.frame_capture_mode,
                "last_captured_sim_time_s": round(self.last_captured_sim_time_s, 3),
                "is_busy": self.is_busy,
            }

    def preview_instruction(
        self,
        instruction: str,
        mode: str = "Model-Based (Stage 7)",
    ) -> PreviewBundle:
        """Parse and plan a command strictly from RGB-D perception without moving the robot."""
        with self.lock:
            self.last_error = None
            self.last_instruction = instruction
            self.last_planning_mode = mode
            scene_obs = self.refresh_perception(save_artifacts=False)
            assert self.latest_cam_obs is not None
            cam_params = self.latest_cam_obs.camera_params
            rstate = read_robot_state(self.runner.model, self.runner.data)
            pstate = RobotPlanningState(
                end_effector_position=tuple(float(v) for v in rstate.end_effector_position),  # type: ignore[arg-type]
                camera_params=cam_params,
            )

            t0 = time.perf_counter()
            parse_res = self.command_service.process_instruction(instruction, scene_observation=scene_obs)
            if mode == "Geometric Baseline (Stage 4+5B)":
                plan = create_plan(parse_res, scene_obs, pstate, self.planning_cfg)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                bundle = PreviewBundle(
                    instruction=instruction,
                    mode=mode,
                    parse_result=parse_res,
                    baseline_plan=plan,
                    model_based_result=None,
                    planning_time_ms=elapsed_ms,
                )
            else:
                planner = self._ensure_planner()
                mb_res = planner.create_plan(
                    command=parse_res,
                    scene_observation=scene_obs,
                    robot_state=rstate,
                    planning_robot_state=pstate,
                )
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                bundle = PreviewBundle(
                    instruction=instruction,
                    mode=mode,
                    parse_result=parse_res,
                    baseline_plan=mb_res.selected_plan,
                    model_based_result=mb_res,
                    planning_time_ms=elapsed_ms,
                )

            self.latest_preview = bundle
            return bundle

    def execute_instruction(
        self,
        instruction: str,
        mode: str = "Model-Based (Stage 7)",
        save_log: bool = True,
    ) -> dict[str, Any]:
        """Explicitly execute a manipulation task using Stage 5B or Stage 7 services."""
        with self.lock:
            if self.is_busy:
                raise RuntimeError("Simulation is already busy executing a manipulation command.")
            self.is_busy = True
            self.last_error = None
            self.last_instruction = instruction
            self.last_planning_mode = mode
            cam: MuJoCoCamera | None = None
            manip: ManipulationService | None = None
            try:
                scene_obs = self.refresh_perception(save_artifacts=False)
                assert self.latest_cam_obs is not None
                cam = self._create_overview_camera()
                manip = self._create_manipulation_service(cam)

                if mode == "Geometric Baseline (Stage 4+5B)":
                    rstate = read_robot_state(self.runner.model, self.runner.data)
                    pstate = RobotPlanningState(
                        end_effector_position=tuple(float(v) for v in rstate.end_effector_position),  # type: ignore[arg-type]
                        camera_params=self.latest_cam_obs.camera_params,
                    )
                    parse_res = self.command_service.process_instruction(instruction, scene_observation=scene_obs)
                    plan = create_plan(parse_res, scene_obs, pstate, self.planning_cfg)
                    executor = PlanExecutor(manip)
                    res_5b: PlanExecutionResult = executor.execute_plan(
                        plan,
                        initial_observation=scene_obs,
                        save_log=save_log,
                        log_dir=self.paths.root_dir / "artifacts" / "stage5b",
                    )
                    summary = {
                        "mode": mode,
                        "record_id": res_5b.execution_id,
                        "success": bool(res_5b.success),
                        "status": res_5b.status,
                        "instruction": instruction,
                        "completed_tasks": res_5b.completed_tasks,
                        "total_tasks": res_5b.total_tasks,
                        "reason": res_5b.reason,
                        "log_path": res_5b.log_path,
                        "payload": res_5b.to_dict(),
                    }
                else:
                    planner = self._ensure_planner()
                    dec_svc = DecisionExecutionService(
                        manipulation_service=manip,
                        planner=planner,
                        stage7_config_path=self.paths.configs_dir / "stage7_config.json",
                    )
                    log_dir = self.paths.root_dir / "artifacts" / "stage8" / "executions"
                    rep: DecisionExecutionReport = dec_svc.execute_instruction(
                        instruction=instruction,
                        initial_observation=scene_obs,
                        save_log=save_log,
                        log_dir=log_dir,
                    )
                    summary = {
                        "mode": mode,
                        "record_id": rep.decision_id,
                        "success": bool(rep.success),
                        "status": rep.status,
                        "instruction": instruction,
                        "completed_tasks": rep.execution_result.completed_tasks if rep.execution_result else 0,
                        "total_tasks": rep.execution_result.total_tasks if rep.execution_result else 0,
                        "reason": rep.execution_result.reason if rep.execution_result else rep.planning_result.reason,
                        "log_path": rep.log_path,
                        "payload": rep.to_dict(),
                    }

                self.latest_execution = summary
                # Close thread-local execution renderer before capturing fresh post-execution snapshots
                if manip is not None:
                    manip.close()
                    manip = None
                if cam is not None:
                    cam.close()
                    cam = None
                self.refresh_perception(save_artifacts=False)
                if self.selected_camera_view != "overview":
                    self.capture_camera_view(self.selected_camera_view)
                return summary
            except Exception as exc:
                self.last_error = f"Execution error: {exc}"
                logger.exception("Dashboard execution error for %r", instruction)
                raise
            finally:
                if manip is not None:
                    manip.close()
                if cam is not None:
                    cam.close()
                self.is_busy = False


class SessionSimulationRegistry:
    """Thread-safe registry giving each Streamlit session an isolated MuJoCo runtime."""

    def __init__(self, root_dir: Path | str | None = None) -> None:
        self._lock = threading.RLock()
        self._sessions: dict[str, SessionSimulationContext] = {}
        self._root_dir = Path(root_dir) if root_dir is not None else PathConfig().root_dir
        self._shared_predictor: Any | None = None

    def get_shared_predictor(self) -> Any | None:
        """Lazily load verified immutable Stage 6 checkpoints once across sessions."""
        with self._lock:
            if self._shared_predictor is None:
                from world_model import WorldModelPredictor, verify_world_model_checkpoints

                ckpt_dir = self._root_dir / "artifacts" / "stage6" / "checkpoints"
                verify_world_model_checkpoints(checkpoint_dir=ckpt_dir)
                self._shared_predictor = WorldModelPredictor.from_checkpoint_dir(
                    checkpoint_dir=ckpt_dir,
                    device="auto",
                )
            return self._shared_predictor

    def get_or_create(self, session_id: str | None = None) -> SessionSimulationContext:
        sid = session_id or uuid.uuid4().hex[:12]
        with self._lock:
            if sid not in self._sessions:
                try:
                    pred = self.get_shared_predictor()
                except Exception as exc:
                    logger.warning("Shared Stage 6 checkpoint preload deferred/unavailable: %s", exc)
                    pred = None
                self._sessions[sid] = SessionSimulationContext(
                    session_id=sid,
                    shared_predictor=pred,
                    root_dir=self._root_dir,
                )
            return self._sessions[sid]

    def session_count(self) -> int:
        with self._lock:
            return len(self._sessions)

    def close_session(self, session_id: str) -> None:
        with self._lock:
            ctx = self._sessions.pop(session_id, None)
        if ctx is not None:
            ctx.close()

    def close_all(self) -> None:
        with self._lock:
            ctxs = list(self._sessions.values())
            self._sessions.clear()
        for ctx in ctxs:
            ctx.close()
