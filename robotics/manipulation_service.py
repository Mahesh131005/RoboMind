"""Stage 5B manipulation service combining motion, gripper, safety, and camera verification."""

from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import mujoco
import numpy as np

from configs import PathConfig
from perception import MuJoCoCamera, SceneObservation, SceneUnderstanding
from perception.scene_understanding import ObjectDetection
from robotics.execution_service import ExecutionResult, MotionExecutionService
from robotics.grasp_planner import GraspConfig, GraspPlan, GraspPlanner, GraspPlanningError
from robotics.gripper_controller import GripperConfig, GripperController
from robotics.robot_state import read_robot_state
from robotics.safety_monitor import ContactEvent, SafetyMonitor, TaskContactPolicy

logger = logging.getLogger("robomind.robotics.manipulation_service")


@dataclass(frozen=True)
class ManipulationConfig:
    """Timing, retry, and camera-verification tolerances for manipulation."""

    max_pick_retries: int = 1
    lift_verification_min_dz_m: float = 0.040
    placement_verification_xy_tol_m: float = 0.045
    placement_verification_z_tol_m: float = 0.035
    settle_steps_after_release: int = 150
    approach_duration_s: float = 1.2
    descend_duration_s: float = 0.9
    lift_duration_s: float = 0.9
    transit_duration_s: float = 1.4
    place_duration_s: float = 0.9
    retreat_duration_s: float = 0.9

    @classmethod
    def from_json(cls, config_path: Path | str | None = None) -> ManipulationConfig:
        target = (
            Path(config_path)
            if config_path is not None
            else PathConfig().configs_dir / "robotics_config.json"
        )
        if not target.is_file():
            return cls()
        payload: dict[str, Any] = json.loads(target.read_text(encoding="utf-8"))
        m = payload.get("manipulation", {})
        return cls(
            max_pick_retries=int(m.get("max_pick_retries", 1)),
            lift_verification_min_dz_m=float(m.get("lift_verification_min_dz_m", 0.040)),
            placement_verification_xy_tol_m=float(m.get("placement_verification_xy_tol_m", 0.045)),
            placement_verification_z_tol_m=float(m.get("placement_verification_z_tol_m", 0.035)),
            settle_steps_after_release=int(m.get("settle_steps_after_release", 150)),
            approach_duration_s=float(m.get("approach_duration_s", 1.2)),
            descend_duration_s=float(m.get("descend_duration_s", 0.9)),
            lift_duration_s=float(m.get("lift_duration_s", 0.9)),
            transit_duration_s=float(m.get("transit_duration_s", 1.4)),
            place_duration_s=float(m.get("place_duration_s", 0.9)),
            retreat_duration_s=float(m.get("retreat_duration_s", 0.9)),
        )


@dataclass(frozen=True)
class ManipulationResult:
    """Structured execution and verification record for pick/place/pick-and-place."""

    success: bool
    status: str  # SUCCESS, PARTIAL, FAILED, GRASP_FAILED, SAFETY_STOP, VERIFICATION_FAILED
    operation: str  # PICK, PLACE, PICK_AND_PLACE
    object_id: str
    planned_grasp_pos: tuple[float, float, float] | None
    planned_placement_pos: tuple[float, float, float] | None
    observed_initial_pos: tuple[float, float, float] | None
    observed_lifted_pos: tuple[float, float, float] | None
    observed_final_pos: tuple[float, float, float] | None
    placement_error_m: float | None
    grasp_verified: bool
    placement_verified: bool
    grasp_duration_s: float
    place_duration_s: float
    gripper_opening_width_m: float
    ik_results: list[dict[str, Any]] = field(default_factory=list)
    trajectory_results: list[dict[str, Any]] = field(default_factory=list)
    contact_events: list[dict[str, Any]] = field(default_factory=list)
    robot_state_after: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)


def _match_detection_by_id(obs: SceneObservation, object_id: str) -> ObjectDetection | None:
    for det in obs.objects:
        if det.object_id == object_id:
            return det
    if object_id.startswith("cube_"):
        color_guess = object_id.replace("cube_", "").upper()
        for det in obs.objects:
            if det.category.lower() == "cube" and det.color.upper() == color_guess:
                return det
    return None


def _ik_summary(res: ExecutionResult, stage_name: str) -> dict[str, Any]:
    ik = res.ik_result
    return {
        "stage": stage_name,
        "success": ik.success if ik is not None else False,
        "position_error_m": ik.position_error_m if ik is not None else None,
        "orientation_error_rad": ik.orientation_error_rad if ik is not None else None,
        "iterations": ik.iterations if ik is not None else None,
    }


def _traj_summary(res: ExecutionResult, stage_name: str) -> dict[str, Any]:
    ctrl = res.controller_result
    return {
        "stage": stage_name,
        "status": res.status,
        "success": res.success,
        "position_error_m": res.position_error_m,
        "steps_executed": ctrl.steps_executed if ctrl is not None else 0,
        "max_tracking_error_rad": ctrl.max_tracking_error_rad if ctrl is not None else None,
        "stop_reason": res.stop_reason,
    }


class ManipulationService:
    """Executes calibrated pick, place, and pick-and-place with camera verification."""

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        camera: MuJoCoCamera | None = None,
        scene_understanding: SceneUnderstanding | None = None,
        config_path: Path | str | None = None,
    ) -> None:
        self.model = model
        self.data = data
        self.config = ManipulationConfig.from_json(config_path)
        self.grasp_planner = GraspPlanner(GraspConfig.from_json(config_path))
        self.gripper = GripperController(model, data, config=GripperConfig.from_json(config_path))
        self.safety_monitor = SafetyMonitor(model, kinematics=self.gripper.kinematics)
        self.motion_service = MotionExecutionService(
            model,
            data,
            kinematics=self.gripper.kinematics,
            safety_monitor=self.safety_monitor,
        )
        self._owns_camera = camera is None
        self.camera: MuJoCoCamera = camera or MuJoCoCamera(model, data, camera_name="overview")
        self.scene_understanding: SceneUnderstanding = scene_understanding or SceneUnderstanding()

        home_state = read_robot_state(model, data, kinematics=self.gripper.kinematics)
        self._home_ee_pos = home_state.end_effector_position.copy()
        self._home_ee_rot = home_state.end_effector_orientation.copy()

    def close(self) -> None:
        if self._owns_camera:
            self.camera.close()

    def capture_scene_observation(self) -> SceneObservation:
        """Capture a fresh RGB-D observation and run Stage 2 perception."""
        cam_obs = self.camera.capture_observation()
        return self.scene_understanding.detect_scene(
            rgb=cam_obs.rgb,
            depth=cam_obs.depth,
            camera_parameters=cam_obs.camera_params,
            timestamp=cam_obs.timestamp,
        )

    def _robot_state_snapshot(self) -> dict[str, Any]:
        st = read_robot_state(self.model, self.data, kinematics=self.gripper.kinematics)
        return {
            "joint_positions": [round(float(v), 5) for v in st.joint_positions],
            "end_effector_position": [round(float(v), 5) for v in st.end_effector_position],
            "gripper_state": [round(float(v), 5) for v in st.gripper_state],
            "simulation_time": round(float(st.simulation_time), 4),
        }

    def _step_hold_arm(self, num_steps: int, step_callback: Any | None = None) -> None:
        hold_q = np.array(
            [self.data.qpos[i] for i in self.gripper.kinematics.arm_qpos_indices],
            dtype=np.float64,
        )
        for idx in range(num_steps):
            self.motion_service.controller.set_arm_targets(hold_q, clamp=True)
            mujoco.mj_step(self.model, self.data)
            if step_callback is not None:
                step_callback(idx, self.data)

    def _serialize_contacts(self, events: Sequence[ContactEvent]) -> list[dict[str, Any]]:
        return [asdict(e) for e in events]

    def _move_home_for_observation(
        self,
        step_callback: Any | None = None,
        realtime: bool = False,
        cancel_check: Callable[[], bool] | None = None,
    ) -> ExecutionResult:
        self.safety_monitor.clear_contact_policy()
        return self.motion_service.move_to_pose(
            target_position=self._home_ee_pos,
            target_orientation=self._home_ee_rot,
            duration=self.config.approach_duration_s,
            cancel_check=cancel_check,
            step_callback=step_callback,
            realtime=realtime,
        )

    def pick_object(
        self,
        object_id: str,
        initial_observation: SceneObservation | None = None,
        step_callback: Any | None = None,
        cancel_check: Callable[[], bool] | None = None,
        realtime: bool = False,
    ) -> ManipulationResult:
        """Execute calibrated top-down pick and verify lift using contacts + camera."""
        t0 = time.perf_counter()
        warnings: list[str] = []
        ik_logs: list[dict[str, Any]] = []
        traj_logs: list[dict[str, Any]] = []
        contact_logs: list[dict[str, Any]] = []

        obs = initial_observation or self.capture_scene_observation()
        det = _match_detection_by_id(obs, object_id)
        if det is None:
            return ManipulationResult(
                success=False,
                status="FAILED",
                operation="PICK",
                object_id=object_id,
                planned_grasp_pos=None,
                planned_placement_pos=None,
                observed_initial_pos=None,
                observed_lifted_pos=None,
                observed_final_pos=None,
                placement_error_m=None,
                grasp_verified=False,
                placement_verified=False,
                grasp_duration_s=time.perf_counter() - t0,
                place_duration_s=0.0,
                gripper_opening_width_m=self.gripper.read_gripper_state().opening_width_m,
                robot_state_after=self._robot_state_snapshot(),
                reason=f"Target {object_id!r} was not detected in camera SceneObservation.",
            )

        observed_init = det.position_world
        max_attempts = 1 + max(0, self.config.max_pick_retries)
        last_reason = "Pick failed."
        last_status = "GRASP_FAILED"
        grasp_plan: GraspPlan | None = None

        for attempt in range(1, max_attempts + 1):
            if attempt > 1:
                warnings.append(f"Retrying pick for {object_id} (attempt {attempt}/{max_attempts}).")
                obs = self.capture_scene_observation()
                det_retry = _match_detection_by_id(obs, object_id)
                if det_retry is None:
                    last_reason = f"Target {object_id!r} lost from camera view before retry."
                    last_status = "FAILED"
                    break
                det = det_retry

            try:
                grasp_plan = self.grasp_planner.plan_top_down_grasp(
                    object_id=object_id,
                    object_position_world=det.position_world,
                    top_down_orientation=self._home_ee_rot,
                )
            except GraspPlanningError as exc:
                return ManipulationResult(
                    success=False,
                    status="FAILED",
                    operation="PICK",
                    object_id=object_id,
                    planned_grasp_pos=None,
                    planned_placement_pos=None,
                    observed_initial_pos=observed_init,
                    observed_lifted_pos=None,
                    observed_final_pos=None,
                    placement_error_m=None,
                    grasp_verified=False,
                    placement_verified=False,
                    grasp_duration_s=time.perf_counter() - t0,
                    place_duration_s=0.0,
                    gripper_opening_width_m=self.gripper.read_gripper_state().opening_width_m,
                    robot_state_after=self._robot_state_snapshot(),
                    reason=str(exc),
                )

            # 1-2. Open gripper and move above target with strict non-contact safety.
            self.safety_monitor.clear_contact_policy()
            self.gripper.open_gripper(wait=True, step_callback=step_callback)

            pre_res = self.motion_service.move_to_pose(
                target_position=grasp_plan.pre_grasp_hand_pos,
                target_orientation=grasp_plan.orientation_matrix,
                duration=self.config.approach_duration_s,
                cancel_check=cancel_check,
                step_callback=step_callback,
                realtime=realtime,
            )
            ik_logs.append(_ik_summary(pre_res, f"approach_{attempt}"))
            traj_logs.append(_traj_summary(pre_res, f"approach_{attempt}"))
            contact_logs.extend(self._serialize_contacts(pre_res.safety_events))
            if not pre_res.success:
                last_status = "SAFETY_STOP" if pre_res.status == "SAFETY_STOP" else "FAILED"
                last_reason = pre_res.stop_reason or "Pre-grasp approach failed."
                if last_status == "SAFETY_STOP":
                    break
                continue

            # 3. Allow ONLY finger <-> target_object contact during descend & grasp close.
            self.safety_monitor.set_contact_policy(
                TaskContactPolicy(
                    active_target_body=object_id,
                    allow_finger_target_contact=True,
                    require_grasp_maintained=False,
                )
            )
            desc_res = self.motion_service.move_to_pose(
                target_position=grasp_plan.grasp_hand_pos,
                target_orientation=grasp_plan.orientation_matrix,
                duration=self.config.descend_duration_s,
                cancel_check=cancel_check,
                step_callback=step_callback,
                realtime=realtime,
            )
            ik_logs.append(_ik_summary(desc_res, f"descend_{attempt}"))
            traj_logs.append(_traj_summary(desc_res, f"descend_{attempt}"))
            contact_logs.extend(self._serialize_contacts(desc_res.safety_events))
            if not desc_res.success:
                self.safety_monitor.clear_contact_policy()
                last_status = "SAFETY_STOP" if desc_res.status == "SAFETY_STOP" else "FAILED"
                last_reason = desc_res.stop_reason or "Descend to grasp failed."
                if last_status == "SAFETY_STOP":
                    break
                continue

            # 4. Close gripper and require active finger contact on target.
            close_res = self.gripper.close_gripper(
                wait=True,
                require_contact=True,
                target_body_name=object_id,
                step_callback=step_callback,
            )
            if not close_res.success:
                # Safely open gripper and retract before any retry/exit.
                self.gripper.open_gripper(wait=True, step_callback=step_callback)
                self.safety_monitor.clear_contact_policy()
                self.motion_service.move_to_pose(
                    target_position=grasp_plan.pre_grasp_hand_pos,
                    target_orientation=grasp_plan.orientation_matrix,
                    duration=self.config.retreat_duration_s,
                    realtime=realtime,
                )
                last_status = "GRASP_FAILED"
                last_reason = close_res.reason
                continue

            # 5. Lift object while continuously monitoring grasp contact maintenance.
            self.safety_monitor.set_contact_policy(
                TaskContactPolicy(
                    active_target_body=object_id,
                    allow_finger_target_contact=True,
                    require_grasp_maintained=True,
                )
            )
            lift_res = self.motion_service.move_to_pose(
                target_position=grasp_plan.lift_hand_pos,
                target_orientation=grasp_plan.orientation_matrix,
                duration=self.config.lift_duration_s,
                cancel_check=cancel_check,
                step_callback=step_callback,
                realtime=realtime,
            )
            ik_logs.append(_ik_summary(lift_res, f"lift_{attempt}"))
            traj_logs.append(_traj_summary(lift_res, f"lift_{attempt}"))
            contact_logs.extend(self._serialize_contacts(lift_res.safety_events))
            if not lift_res.success:
                # Hold gripper state on safety stop (never drop mid-air!).
                last_status = "SAFETY_STOP" if lift_res.status == "SAFETY_STOP" else "GRASP_FAILED"
                last_reason = lift_res.stop_reason or "Lift failed."
                break

            # 6. Camera-based + contact-based lift verification.
            contact_still_ok, _ = self.gripper.verify_grasp_contact(target_body_name=object_id)
            lift_obs = self.capture_scene_observation()
            lifted_det = _match_detection_by_id(lift_obs, object_id)

            observed_lifted_pos = lifted_det.position_world if lifted_det is not None else None
            camera_lifted = (
                observed_lifted_pos is not None
                and (observed_lifted_pos[2] - observed_init[2]) >= self.config.lift_verification_min_dz_m
            )
            if not contact_still_ok:
                last_status = "GRASP_FAILED"
                last_reason = f"Finger contact lost after lift for {object_id}."
                continue
            if lifted_det is None:
                warnings.append(
                    f"Camera could not observe {object_id} at lift height (occluded by gripper); "
                    "relying on verified bilateral finger contacts + opening width."
                )
            elif not camera_lifted:
                last_status = "GRASP_FAILED"
                last_reason = (
                    f"Camera lift verification failed: initial_z={observed_init[2]:.3f} m, "
                    f"observed_z={observed_lifted_pos[2]:.3f} m."
                )
                self.gripper.open_gripper(wait=True, step_callback=step_callback)
                self.safety_monitor.clear_contact_policy()
                continue

            return ManipulationResult(
                success=True,
                status="SUCCESS",
                operation="PICK",
                object_id=object_id,
                planned_grasp_pos=tuple(float(v) for v in grasp_plan.grasp_hand_pos),
                planned_placement_pos=None,
                observed_initial_pos=observed_init,
                observed_lifted_pos=observed_lifted_pos,
                observed_final_pos=observed_lifted_pos,
                placement_error_m=None,
                grasp_verified=True,
                placement_verified=False,
                grasp_duration_s=time.perf_counter() - t0,
                place_duration_s=0.0,
                gripper_opening_width_m=self.gripper.read_gripper_state().opening_width_m,
                ik_results=ik_logs,
                trajectory_results=traj_logs,
                contact_events=contact_logs,
                robot_state_after=self._robot_state_snapshot(),
                warnings=warnings,
                reason="Object picked and verified lifted.",
            )

        return ManipulationResult(
            success=False,
            status=last_status,
            operation="PICK",
            object_id=object_id,
            planned_grasp_pos=(
                tuple(float(v) for v in grasp_plan.grasp_hand_pos)
                if grasp_plan is not None
                else None
            ),
            planned_placement_pos=None,
            observed_initial_pos=observed_init,
            observed_lifted_pos=None,
            observed_final_pos=None,
            placement_error_m=None,
            grasp_verified=False,
            placement_verified=False,
            grasp_duration_s=time.perf_counter() - t0,
            place_duration_s=0.0,
            gripper_opening_width_m=self.gripper.read_gripper_state().opening_width_m,
            ik_results=ik_logs,
            trajectory_results=traj_logs,
            contact_events=contact_logs,
            robot_state_after=self._robot_state_snapshot(),
            warnings=warnings,
            reason=last_reason,
        )

    def place_object(
        self,
        object_id: str,
        target_position: Sequence[float] | np.ndarray,
        step_callback: Any | None = None,
        cancel_check: Callable[[], bool] | None = None,
        realtime: bool = False,
        return_home_after: bool = True,
        place_yaw_rad: float = 0.0,
    ) -> ManipulationResult:
        """Place currently held object at ``target_position`` and verify via camera."""
        t0 = time.perf_counter()
        warnings: list[str] = []
        ik_logs: list[dict[str, Any]] = []
        traj_logs: list[dict[str, Any]] = []
        contact_logs: list[dict[str, Any]] = []
        tgt_tuple = tuple(float(v) for v in target_position)

        try:
            transit_pos, release_pos, retreat_pos = self.grasp_planner.compute_place_hand_poses(
                target_position
            )
            place_rot = GraspPlanner.rotation_with_yaw(self._home_ee_rot, float(place_yaw_rad))
        except GraspPlanningError as exc:
            return ManipulationResult(
                success=False,
                status="FAILED",
                operation="PLACE",
                object_id=object_id,
                planned_grasp_pos=None,
                planned_placement_pos=tgt_tuple,
                observed_initial_pos=None,
                observed_lifted_pos=None,
                observed_final_pos=None,
                placement_error_m=None,
                grasp_verified=False,
                placement_verified=False,
                grasp_duration_s=0.0,
                place_duration_s=time.perf_counter() - t0,
                gripper_opening_width_m=self.gripper.read_gripper_state().opening_width_m,
                robot_state_after=self._robot_state_snapshot(),
                reason=str(exc),
            )

        # 1. Transit above destination while requiring maintained grasp contact.
        self.safety_monitor.set_contact_policy(
            TaskContactPolicy(
                active_target_body=object_id,
                allow_finger_target_contact=True,
                require_grasp_maintained=True,
            )
        )
        transit_res = self.motion_service.move_to_pose(
            target_position=transit_pos,
            target_orientation=place_rot,
            duration=self.config.transit_duration_s,
            cancel_check=cancel_check,
            step_callback=step_callback,
            realtime=realtime,
        )
        ik_logs.append(_ik_summary(transit_res, "transit"))
        traj_logs.append(_traj_summary(transit_res, "transit"))
        contact_logs.extend(self._serialize_contacts(transit_res.safety_events))
        if not transit_res.success:
            # Never open gripper on safety stop while suspended in mid-air!
            return ManipulationResult(
                success=False,
                status="SAFETY_STOP" if transit_res.status == "SAFETY_STOP" else "FAILED",
                operation="PLACE",
                object_id=object_id,
                planned_grasp_pos=None,
                planned_placement_pos=tgt_tuple,
                observed_initial_pos=None,
                observed_lifted_pos=None,
                observed_final_pos=None,
                placement_error_m=None,
                grasp_verified=False,
                placement_verified=False,
                grasp_duration_s=0.0,
                place_duration_s=time.perf_counter() - t0,
                gripper_opening_width_m=self.gripper.read_gripper_state().opening_width_m,
                ik_results=ik_logs,
                trajectory_results=traj_logs,
                contact_events=contact_logs,
                robot_state_after=self._robot_state_snapshot(),
                reason=transit_res.stop_reason or "Transit to target failed.",
            )

        # 2. Lower object gently to release pose (allow surface touchdown settling without false drop alarm).
        self.safety_monitor.set_contact_policy(
            TaskContactPolicy(
                active_target_body=object_id,
                allow_finger_target_contact=True,
                require_grasp_maintained=False,
            )
        )
        desc_res = self.motion_service.move_to_pose(
            target_position=release_pos,
            target_orientation=place_rot,
            duration=self.config.place_duration_s,
            cancel_check=cancel_check,
            step_callback=step_callback,
            realtime=realtime,
        )
        ik_logs.append(_ik_summary(desc_res, "descend_to_place"))
        traj_logs.append(_traj_summary(desc_res, "descend_to_place"))
        contact_logs.extend(self._serialize_contacts(desc_res.safety_events))
        if not desc_res.success:
            return ManipulationResult(
                success=False,
                status="SAFETY_STOP" if desc_res.status == "SAFETY_STOP" else "FAILED",
                operation="PLACE",
                object_id=object_id,
                planned_grasp_pos=None,
                planned_placement_pos=tgt_tuple,
                observed_initial_pos=None,
                observed_lifted_pos=None,
                observed_final_pos=None,
                placement_error_m=None,
                grasp_verified=False,
                placement_verified=False,
                grasp_duration_s=0.0,
                place_duration_s=time.perf_counter() - t0,
                gripper_opening_width_m=self.gripper.read_gripper_state().opening_width_m,
                ik_results=ik_logs,
                trajectory_results=traj_logs,
                contact_events=contact_logs,
                robot_state_after=self._robot_state_snapshot(),
                reason=desc_res.stop_reason or "Descent to placement pose failed.",
            )

        # 3. Release gripper compactly (clears 5 cm cube with tight margin vs container walls/neighbors) and settle.
        self.safety_monitor.set_contact_policy(
            TaskContactPolicy(
                active_target_body=object_id,
                allow_finger_target_contact=True,
                require_grasp_maintained=False,
            )
        )
        release_open_w = min(
            self.gripper.config.open_width_m,
            self.grasp_planner.config.cube_size_m + self.grasp_planner.config.place_release_open_margin_m,
        )
        self.gripper.set_gripper_width(release_open_w, wait=True, step_callback=step_callback)
        self._step_hold_arm(self.config.settle_steps_after_release, step_callback=step_callback)

        # 4. Retreat vertically clear of object and container walls maintaining placement yaw, then open fully & return home.
        retreat_res = self.motion_service.move_to_pose(
            target_position=retreat_pos,
            target_orientation=place_rot,
            duration=self.config.retreat_duration_s,
            cancel_check=cancel_check,
            step_callback=step_callback,
            realtime=realtime,
        )
        ik_logs.append(_ik_summary(retreat_res, "retreat"))
        traj_logs.append(_traj_summary(retreat_res, "retreat"))
        self.safety_monitor.clear_contact_policy()
        if not retreat_res.success:
            return ManipulationResult(
                success=False,
                status="SAFETY_STOP" if retreat_res.status == "SAFETY_STOP" else "FAILED",
                operation="PLACE",
                object_id=object_id,
                planned_grasp_pos=None,
                planned_placement_pos=tgt_tuple,
                observed_initial_pos=None,
                observed_lifted_pos=None,
                observed_final_pos=None,
                placement_error_m=None,
                grasp_verified=True,
                placement_verified=False,
                grasp_duration_s=0.0,
                place_duration_s=time.perf_counter() - t0,
                gripper_opening_width_m=self.gripper.read_gripper_state().opening_width_m,
                ik_results=ik_logs,
                trajectory_results=traj_logs,
                contact_events=self._serialize_contacts(retreat_res.safety_events),
                robot_state_after=self._robot_state_snapshot(),
                reason=retreat_res.stop_reason or "Retreat after placement failed.",
            )

        self.gripper.open_gripper(wait=True, step_callback=step_callback)
        if return_home_after:
            home_res = self._move_home_for_observation(
                step_callback=step_callback,
                realtime=realtime,
                cancel_check=cancel_check,
            )
            ik_logs.append(_ik_summary(home_res, "return_home"))
            traj_logs.append(_traj_summary(home_res, "return_home"))

        # 5. Camera-based placement verification (never uses simulator qpos!).
        post_obs = self.capture_scene_observation()
        placed_det = _match_detection_by_id(post_obs, object_id)
        if placed_det is None:
            warnings.append(
                f"Camera could not observe {object_id} after placement "
                "(e.g., occluded behind container walls)."
            )
            return ManipulationResult(
                success=False,
                status="PARTIAL",
                operation="PLACE",
                object_id=object_id,
                planned_grasp_pos=None,
                planned_placement_pos=tgt_tuple,
                observed_initial_pos=None,
                observed_lifted_pos=None,
                observed_final_pos=None,
                placement_error_m=None,
                grasp_verified=True,
                placement_verified=False,
                grasp_duration_s=0.0,
                place_duration_s=time.perf_counter() - t0,
                gripper_opening_width_m=self.gripper.read_gripper_state().opening_width_m,
                ik_results=ik_logs,
                trajectory_results=traj_logs,
                contact_events=contact_logs,
                robot_state_after=self._robot_state_snapshot(),
                warnings=warnings,
                reason="Placement verification inconclusive: object occluded from overview camera.",
            )

        obs_final = placed_det.position_world
        xy_err = float(np.linalg.norm(np.array(obs_final[:2]) - np.array(tgt_tuple[:2])))
        z_err = float(abs(obs_final[2] - tgt_tuple[2]))
        total_err = float(np.linalg.norm(np.array(obs_final) - np.array(tgt_tuple)))

        verified = (
            xy_err <= self.config.placement_verification_xy_tol_m
            and z_err <= self.config.placement_verification_z_tol_m
        )
        status = "SUCCESS" if verified else "VERIFICATION_FAILED"
        reason = (
            f"Placement verified via camera (xy_err={xy_err * 100:.2f} cm, z_err={z_err * 100:.2f} cm)."
            if verified
            else f"Observed {object_id} at {np.round(obs_final, 3)} differs from target {np.round(tgt_tuple, 3)} "
            f"(xy_err={xy_err * 100:.2f} cm, z_err={z_err * 100:.2f} cm)."
        )
        return ManipulationResult(
            success=verified,
            status=status,
            operation="PLACE",
            object_id=object_id,
            planned_grasp_pos=None,
            planned_placement_pos=tgt_tuple,
            observed_initial_pos=None,
            observed_lifted_pos=None,
            observed_final_pos=obs_final,
            placement_error_m=total_err,
            grasp_verified=True,
            placement_verified=verified,
            grasp_duration_s=0.0,
            place_duration_s=time.perf_counter() - t0,
            gripper_opening_width_m=self.gripper.read_gripper_state().opening_width_m,
            ik_results=ik_logs,
            trajectory_results=traj_logs,
            contact_events=contact_logs,
            robot_state_after=self._robot_state_snapshot(),
            warnings=warnings,
            reason=reason,
        )

    def pick_and_place(
        self,
        object_id: str,
        target_position: Sequence[float] | np.ndarray,
        initial_observation: SceneObservation | None = None,
        step_callback: Any | None = None,
        cancel_check: Callable[[], bool] | None = None,
        realtime: bool = False,
        return_home_after: bool = True,
        place_yaw_rad: float = 0.0,
    ) -> ManipulationResult:
        """Execute combined pick and place with end-to-end camera verification."""
        pick_res = self.pick_object(
            object_id=object_id,
            initial_observation=initial_observation,
            step_callback=step_callback,
            cancel_check=cancel_check,
            realtime=realtime,
        )
        if not pick_res.success:
            return ManipulationResult(
                success=False,
                status=pick_res.status,
                operation="PICK_AND_PLACE",
                object_id=object_id,
                planned_grasp_pos=pick_res.planned_grasp_pos,
                planned_placement_pos=tuple(float(v) for v in target_position),
                observed_initial_pos=pick_res.observed_initial_pos,
                observed_lifted_pos=pick_res.observed_lifted_pos,
                observed_final_pos=None,
                placement_error_m=None,
                grasp_verified=False,
                placement_verified=False,
                grasp_duration_s=pick_res.grasp_duration_s,
                place_duration_s=0.0,
                gripper_opening_width_m=pick_res.gripper_opening_width_m,
                ik_results=pick_res.ik_results,
                trajectory_results=pick_res.trajectory_results,
                contact_events=pick_res.contact_events,
                robot_state_after=pick_res.robot_state_after,
                warnings=pick_res.warnings,
                reason=pick_res.reason,
            )

        place_res = self.place_object(
            object_id=object_id,
            target_position=target_position,
            step_callback=step_callback,
            cancel_check=cancel_check,
            realtime=realtime,
            return_home_after=return_home_after,
            place_yaw_rad=place_yaw_rad,
        )
        return ManipulationResult(
            success=place_res.success,
            status=place_res.status,
            operation="PICK_AND_PLACE",
            object_id=object_id,
            planned_grasp_pos=pick_res.planned_grasp_pos,
            planned_placement_pos=place_res.planned_placement_pos,
            observed_initial_pos=pick_res.observed_initial_pos,
            observed_lifted_pos=pick_res.observed_lifted_pos,
            observed_final_pos=place_res.observed_final_pos,
            placement_error_m=place_res.placement_error_m,
            grasp_verified=pick_res.grasp_verified,
            placement_verified=place_res.placement_verified,
            grasp_duration_s=pick_res.grasp_duration_s,
            place_duration_s=place_res.place_duration_s,
            gripper_opening_width_m=place_res.gripper_opening_width_m,
            ik_results=pick_res.ik_results + place_res.ik_results,
            trajectory_results=pick_res.trajectory_results + place_res.trajectory_results,
            contact_events=pick_res.contact_events + place_res.contact_events,
            robot_state_after=place_res.robot_state_after,
            warnings=pick_res.warnings + place_res.warnings,
            reason=place_res.reason,
        )
