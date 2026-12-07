"""Offline MuJoCo physics transition generator for Stage 6 world-model training."""

from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

import mujoco
import numpy as np

from configs import PathConfig
from perception.scene_understanding import ObjectDetection, SceneObservation
from planning.schemas import PrimitiveAction
from robotics.grasp_planner import GraspPlanner
from robotics.gripper_controller import GripperController
from robotics.ik_solver import DampedLeastSquaresIKSolver
from robotics.manipulation_service import ManipulationService
from robotics.robot_controller import RobotController
from robotics.robot_state import inspect_robot_kinematics, read_robot_state
from robotics.safety_monitor import SafetyMonitor, TaskContactPolicy
from robotics.trajectory import TrajectoryConfig, generate_cartesian_trajectory
from simulation import SimulationRunner, load_stage1_config
from world_model.action_encoder import ActionEncoder
from world_model.schemas import CUBE_ORDER, WORLD_MODEL_SCHEMA_VERSION, RobotAction, WorldState
from world_model.state_encoder import OfflineSimulatorStateReader, StateFeatureEncoder

logger = logging.getLogger("robomind.world_model.data_collection")


@dataclass(frozen=True)
class DataCollectionConfig:
    """Configuration for generating Stage 6 MuJoCo transition datasets."""

    seed: int = 202606
    horizon_s: float = 0.10
    steps_per_horizon: int = 50
    sample_stride_steps: int = 25
    num_pick_place_episodes: int = 16
    num_multi_object_episodes: int = 6
    num_push_contact_episodes: int = 22
    num_free_and_release_episodes: int = 10
    enable_domain_randomization: bool = True
    mass_scale_range: tuple[float, float] = (0.75, 1.35)
    friction_scale_range: tuple[float, float] = (0.75, 1.25)

    @classmethod
    def from_json(cls, config_path: Path | str | None = None) -> DataCollectionConfig:
        target = (
            Path(config_path)
            if config_path is not None
            else PathConfig().configs_dir / "world_model_config.json"
        )
        if not target.is_file():
            return cls()
        payload = json.loads(target.read_text(encoding="utf-8"))
        dc = payload.get("data_collection", {})
        horizon_s = float(payload.get("prediction_horizon_s", 0.10))
        steps_h = int(payload.get("steps_per_horizon", 50))
        m_range = dc.get("domain_randomization_mass_range", [0.06, 0.11])
        # Default cube mass is 0.08 kg in robomind_scene.xml
        mass_scale = (float(m_range[0]) / 0.08, float(m_range[1]) / 0.08)
        f_range = dc.get("domain_randomization_friction_range", [0.75, 1.25])
        return cls(
            seed=int(dc.get("seed", 202606)),
            horizon_s=horizon_s,
            steps_per_horizon=steps_h,
            sample_stride_steps=max(10, steps_h // 2),
            num_pick_place_episodes=int(dc.get("num_pick_place_episodes", 16)),
            num_multi_object_episodes=int(dc.get("num_multi_object_episodes", 6)),
            num_push_contact_episodes=int(dc.get("num_push_contact_episodes", 22)),
            num_free_and_release_episodes=int(dc.get("num_free_and_release_episodes", 10)),
            mass_scale_range=mass_scale,
            friction_scale_range=(float(f_range[0]), float(f_range[1])),
        )


@dataclass
class _RecordedStep:
    world_state: WorldState
    primitive: PrimitiveAction
    subject_object_id: str | None
    cmd_qpos: np.ndarray
    target_gripper_width: float
    optional_target_pose: tuple[float, float, float] | None
    has_object_contact: bool


class _EpisodeStepBuffer:
    """Collects per-step MuJoCo physics snapshots and emits `(s_t, a_t, s_{t+H})` tuples."""

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        reader: OfflineSimulatorStateReader,
        steps_per_horizon: int,
        sample_stride_steps: int,
        horizon_s: float,
    ) -> None:
        self.model = model
        self.data = data
        self.reader = reader
        self.steps_per_horizon = int(steps_per_horizon)
        self.sample_stride_steps = int(sample_stride_steps)
        self.horizon_s = float(horizon_s)

        self.active_primitive: PrimitiveAction = PrimitiveAction.APPROACH_OBJECT
        self.active_subject: str | None = None
        self.active_optional_pose: tuple[float, float, float] | None = None
        self.active_gripper_target_w: float = 0.080
        self._arm_gains = reader.kinematics.arm_actuator_gains
        self._arm_dofs = reader.kinematics.arm_dof_indices
        self._arm_aids = reader.kinematics.arm_actuator_ids
        self._arm_ctrl_low = reader.kinematics.arm_ctrl_ranges[:, 0]
        self._arm_ctrl_high = reader.kinematics.arm_ctrl_ranges[:, 1]
        self.segments: list[list[_RecordedStep]] = []
        self._current_segment: list[_RecordedStep] = []

    def begin_segment(
        self,
        primitive: PrimitiveAction,
        subject_object_id: str | None,
        target_gripper_width: float | None = None,
        optional_target_pose: tuple[float, float, float] | None = None,
    ) -> None:
        self.flush_segment()
        self.active_primitive = primitive
        self.active_subject = subject_object_id
        self.active_optional_pose = optional_target_pose
        if target_gripper_width is not None:
            self.active_gripper_target_w = float(target_gripper_width)

    def flush_segment(self) -> None:
        if self._current_segment:
            self.segments.append(self._current_segment)
            self._current_segment = []

    def _detect_object_contact(self) -> bool:
        for i in range(int(self.data.ncon)):
            c = self.data.contact[i]
            if float(c.dist) > 0.002:
                continue
            b1 = mujoco.mj_id2name(
                self.model, mujoco.mjtObj.mjOBJ_BODY, int(self.model.geom_bodyid[int(c.geom1)])
            ) or ""
            b2 = mujoco.mj_id2name(
                self.model, mujoco.mjtObj.mjOBJ_BODY, int(self.model.geom_bodyid[int(c.geom2)])
            ) or ""
            both_cubes = b1.startswith("cube_") and b2.startswith("cube_")
            finger_cube = (
                (b1 in {"left_finger", "right_finger", "hand"} and b2.startswith("cube_"))
                or (b2 in {"left_finger", "right_finger", "hand"} and b1.startswith("cube_"))
            )
            if both_cubes or finger_cube:
                return True
        return False

    def _infer_arm_q_target(self) -> np.ndarray:
        ctrl_raw = np.array([float(self.data.ctrl[aid]) for aid in self._arm_aids], dtype=np.float64)
        bias = np.array([float(self.data.qfrc_bias[idx]) for idx in self._arm_dofs], dtype=np.float64)
        safe_gains = np.where(np.abs(self._arm_gains) > 1e-6, self._arm_gains, 1.0)
        q_est = ctrl_raw - (bias / safe_gains)
        jlim = self.reader.kinematics.arm_joint_limits
        return np.clip(q_est, jlim[:, 0], jlim[:, 1])

    def record_step(self, cmd_qpos_override: np.ndarray | None = None) -> None:
        ws = self.reader.read_world_state(self.data)
        q_cmd = (
            np.asarray(cmd_qpos_override, dtype=np.float64).copy()
            if cmd_qpos_override is not None
            else self._infer_arm_q_target()
        )
        # Keep inferred active gripper command synced with actuator8 (0..255 -> 0..0.080m)
        g_ctrl = float(self.data.ctrl[self.reader.kinematics.gripper_actuator_id])
        g_target = float(np.clip((g_ctrl / 255.0) * 0.080, 0.0, 0.080))
        self._current_segment.append(
            _RecordedStep(
                world_state=ws,
                primitive=self.active_primitive,
                subject_object_id=self.active_subject,
                cmd_qpos=q_cmd,
                target_gripper_width=g_target,
                optional_target_pose=self.active_optional_pose,
                has_object_contact=self._detect_object_contact(),
            )
        )

    def build_transitions(self) -> list[tuple[WorldState, RobotAction, WorldState, bool]]:
        self.flush_segment()
        transitions: list[tuple[WorldState, RobotAction, WorldState, bool]] = []
        h = self.steps_per_horizon
        stride = self.sample_stride_steps
        for seg in self.segments:
            if len(seg) <= h:
                continue
            for idx in range(0, len(seg) - h, stride):
                s_t = seg[idx]
                s_next = seg[idx + h]
                # Guard against unphysical MuJoCo pinch explosions or cubes falling off the tabletop.
                sane = True
                for cid in CUBE_ORDER:
                    o_t = s_t.world_state.get_object(cid)
                    o_n = s_next.world_state.get_object(cid)
                    if o_t is None or o_n is None:
                        continue
                    pt = np.asarray(o_t.position_world, dtype=np.float64)
                    pn = np.asarray(o_n.position_world, dtype=np.float64)
                    vt = np.asarray(o_t.linear_velocity, dtype=np.float64)
                    vn = np.asarray(o_n.linear_velocity, dtype=np.float64)
                    if (
                        np.any(np.abs(pt[:2]) > 1.2)
                        or np.any(np.abs(pn[:2]) > 1.2)
                        or pt[2] < -0.05
                        or pn[2] < -0.05
                        or np.linalg.norm(pn - pt) > 0.25
                        or np.linalg.norm(vt) > 2.5
                        or np.linalg.norm(vn) > 2.5
                    ):
                        sane = False
                        break
                if not sane:
                    continue
                any_contact = any(seg[k].has_object_contact for k in range(idx, idx + h + 1, 5))
                act = RobotAction(
                    primitive_action=s_t.primitive,
                    subject_object_id=s_t.subject_object_id,
                    target_joint_positions=tuple(float(v) for v in s_next.cmd_qpos),
                    target_gripper_width=float(s_next.target_gripper_width),
                    duration_seconds=self.horizon_s,
                    optional_target_pose=s_t.optional_target_pose,
                )
                transitions.append((s_t.world_state, act, s_next.world_state, any_contact))
        return transitions


def _apply_temporary_domain_randomization(
    model: mujoco.MjModel,
    rng: np.random.Generator,
    mass_scale_range: tuple[float, float],
    friction_scale_range: tuple[float, float],
) -> tuple[float, float]:
    """Perturb cube masses and sliding friction in temporary in-memory MjModel only."""
    m_scale = float(rng.uniform(*mass_scale_range))
    f_scale = float(rng.uniform(*friction_scale_range))
    for cname in CUBE_ORDER:
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, cname)
        if bid >= 0:
            model.body_mass[bid] *= m_scale
            model.body_inertia[bid] *= m_scale
            for gi in range(model.ngeom):
                if model.geom_bodyid[gi] == bid:
                    model.geom_friction[gi, 0] = np.clip(model.geom_friction[gi, 0] * f_scale, 0.3, 2.0)
    return m_scale, f_scale


def _sample_reachable_tabletop_positions(rng: np.random.Generator, count: int = 4) -> list[tuple[float, float, float]]:
    """Sample separated cube starting/target positions away from the container footprint."""
    placed: list[tuple[float, float]] = []
    # Reserve container box at (0.48, 0.28) +/- 0.14m
    results: list[tuple[float, float, float]] = []
    attempts = 0
    while len(results) < count and attempts < 500:
        attempts += 1
        x = float(rng.uniform(0.35, 0.61))
        y = float(rng.uniform(-0.30, 0.12))
        if abs(x - 0.48) < 0.15 and abs(y - 0.28) < 0.15:
            continue
        if any(np.hypot(x - px, y - py) < 0.085 for px, py in placed):
            continue
        placed.append((x, y))
        results.append((x, y, 0.025))
    while len(results) < count:
        defaults = [(0.44, -0.20, 0.025), (0.56, -0.14, 0.025), (0.44, 0.04, 0.025), (0.58, 0.02, 0.025)]
        results.append(defaults[len(results)])
    return results


def _instrument_manipulation_service(
    manip: ManipulationService,
    recorder: _EpisodeStepBuffer,
) -> None:
    """Instrument Stage 5B execution helpers on a data-collection instance without modifying Stage 5 code."""
    ctrl = manip.motion_service.controller
    orig_exec_traj = ctrl.execute_trajectory
    orig_set_gripper = manip.gripper.set_gripper_width
    orig_close_gripper = manip.gripper.close_gripper
    orig_hold = manip._step_hold_arm

    def wrapped_exec_traj(trajectory, *args, **kwargs):
        orig_cb = kwargs.pop("step_callback", None)

        def rec_cb(step_idx: int, data: mujoco.MjData) -> None:
            q_target = (
                trajectory.positions[step_idx]
                if step_idx < trajectory.num_steps
                else trajectory.positions[-1]
            )
            recorder.record_step(cmd_qpos_override=q_target)
            if orig_cb is not None:
                orig_cb(step_idx, data)

        return orig_exec_traj(trajectory, *args, step_callback=rec_cb, **kwargs)

    def wrapped_set_gripper(width_m: float, *args, **kwargs):
        orig_cb = kwargs.pop("step_callback", None)
        recorder.begin_segment(
            PrimitiveAction.CLOSE_GRIPPER if width_m < 0.04 else PrimitiveAction.OPEN_GRIPPER,
            recorder.active_subject,
            target_gripper_width=width_m,
            optional_target_pose=recorder.active_optional_pose,
        )

        def rec_cb(step_idx: int, data: mujoco.MjData) -> None:
            recorder.record_step()
            if orig_cb is not None:
                orig_cb(step_idx, data)

        res = orig_set_gripper(width_m, *args, step_callback=rec_cb, **kwargs)
        recorder.flush_segment()
        return res

    def wrapped_close_gripper(*args, **kwargs):
        orig_cb = kwargs.pop("step_callback", None)
        recorder.begin_segment(
            PrimitiveAction.CLOSE_GRIPPER,
            recorder.active_subject,
            target_gripper_width=0.0,
            optional_target_pose=recorder.active_optional_pose,
        )

        def rec_cb(step_idx: int, data: mujoco.MjData) -> None:
            recorder.record_step()
            if orig_cb is not None:
                orig_cb(step_idx, data)

        res = orig_close_gripper(*args, step_callback=rec_cb, **kwargs)
        recorder.flush_segment()
        return res

    def wrapped_hold(num_steps: int, step_callback=None):
        def rec_cb(step_idx: int, data: mujoco.MjData) -> None:
            recorder.record_step()
            if step_callback is not None:
                step_callback(step_idx, data)

        return orig_hold(num_steps, step_callback=rec_cb)

    ctrl.execute_trajectory = wrapped_exec_traj  # type: ignore[method-assign]
    manip.gripper.set_gripper_width = wrapped_set_gripper  # type: ignore[method-assign]
    manip.gripper.close_gripper = wrapped_close_gripper  # type: ignore[method-assign]
    manip._step_hold_arm = wrapped_hold  # type: ignore[method-assign]


def _make_offline_scene_observation(reader: OfflineSimulatorStateReader, data: mujoco.MjData) -> SceneObservation:
    """Create a Stage 2-shaped SceneObservation for offline automated data generation."""
    ws = reader.read_world_state(data)
    dets: list[ObjectDetection] = []
    for obj in ws.objects:
        color = obj.object_id.replace("cube_", "").upper()
        dets.append(
            ObjectDetection(
                object_id=obj.object_id,
                category="cube",
                color=color,
                bbox=(10, 10, 20, 20),
                centroid_pixel=(20.0, 20.0),
                position_world=obj.position_world,
                mask_area=400,
                detection_score=0.95,
            )
        )
    dets.append(
        ObjectDetection(
            object_id="container",
            category="container",
            color="PURPLE",
            bbox=(200, 200, 80, 60),
            centroid_pixel=(240.0, 230.0),
            position_world=(0.48, 0.28, 0.0375),
            mask_area=3000,
            detection_score=0.95,
        )
    )
    return SceneObservation(
        timestamp=ws.timestamp,
        image_width=640,
        image_height=480,
        objects=dets,
        processing_time_ms=1.0,
    )


def _execute_instrumented_pick_place(
    runner: SimulationRunner,
    reader: OfflineSimulatorStateReader,
    recorder: _EpisodeStepBuffer,
    cube_id: str,
    target_pos: tuple[float, float, float],
    place_yaw_rad: float = 0.0,
) -> bool:
    """Run Stage 5B pick_and_place primitives while labeling active trajectory segments."""
    manip = ManipulationService(runner.model, runner.data)
    _instrument_manipulation_service(manip, recorder)
    manip.capture_scene_observation = lambda: _make_offline_scene_observation(reader, runner.data)  # type: ignore[method-assign]

    # Wrap move_to_pose so every phase carries exact primitive & subject labels.
    orig_move = manip.motion_service.move_to_pose
    phase_stack = {"mode": "pick"}

    def labeled_move(target_position, *args, **kwargs):
        tp = tuple(float(v) for v in target_position)
        dur = float(kwargs.get("duration") or 1.0)
        if phase_stack["mode"] == "pick":
            if dur >= 1.1:
                prim = PrimitiveAction.APPROACH_OBJECT
            elif tp[2] < 0.20:
                prim = PrimitiveAction.DESCEND_TO_GRASP
            else:
                prim = PrimitiveAction.LIFT_OBJECT
        else:
            if dur >= 1.2:
                prim = PrimitiveAction.MOVE_TO_TARGET
            elif tp[2] < 0.20:
                prim = PrimitiveAction.DESCEND_TO_PLACE
            else:
                prim = PrimitiveAction.RETREAT
        recorder.begin_segment(prim, cube_id, optional_target_pose=tp)
        res = orig_move(target_position, *args, **kwargs)
        recorder.flush_segment()
        return res

    manip.motion_service.move_to_pose = labeled_move  # type: ignore[method-assign]
    try:
        pick_res = manip.pick_object(cube_id, initial_observation=_make_offline_scene_observation(reader, runner.data))
        if not pick_res.success:
            return False
        phase_stack["mode"] = "place"
        place_res = manip.place_object(
            cube_id,
            target_pos,
            return_home_after=True,
            place_yaw_rad=place_yaw_rad,
        )
        return bool(place_res.success)
    finally:
        manip.close()


def _run_push_episode(
    runner: SimulationRunner,
    reader: OfflineSimulatorStateReader,
    recorder: _EpisodeStepBuffer,
    rng: np.random.Generator,
    subject_cube: str,
) -> None:
    """Execute physical tabletop push / collision trajectories between gripper and cubes."""
    kin = reader.kinematics
    ik_solver = DampedLeastSquaresIKSolver(runner.model, kinematics=kin)
    sm = SafetyMonitor(runner.model, kinematics=kin, min_ee_z=0.05)
    # Allow gripper-cube and cube-cube physical contacts for pushing interactions, while preserving table/wall/self limits.
    for cname in CUBE_ORDER:
        break
    sm.set_contact_policy(TaskContactPolicy(active_target_body=subject_cube, allow_finger_target_contact=True))
    # Data collector custom safety monitor subclass to allow all finger-cube contacts during pushing sweeps.
    orig_classify = sm.classify_contact

    def push_classify(body1: str, body2: str, geom1: str, geom2: str, dist: float):
        ev = orig_classify(body1, body2, geom1, geom2, dist)
        if ev.category == "ROBOT_CUBE" and (
            body1 in {"left_finger", "right_finger"} or body2 in {"left_finger", "right_finger"}
        ):
            return type(ev)(geom1, geom2, body1, body2, dist, "ALLOWED_GRASP", False)
        return ev

    sm.classify_contact = push_classify  # type: ignore[method-assign]
    ctrl = RobotController(runner.model, runner.data, kinematics=kin, safety_monitor=sm)
    gripper = GripperController(runner.model, runner.data, kinematics=kin)

    ws = reader.read_world_state(runner.data)
    cube_pos = np.array(ws.get_object(subject_cube).position_world, dtype=np.float64)  # type: ignore[union-attr]
    st0 = read_robot_state(runner.model, runner.data, kinematics=kin)
    R_home = st0.end_effector_orientation.copy()

    angle = float(rng.uniform(-np.pi, np.pi))
    push_dir = np.array([np.cos(angle), np.sin(angle), 0.0], dtype=np.float64)
    start_xy = cube_pos[:2] - 0.085 * push_dir[:2]
    end_xy = cube_pos[:2] + float(rng.uniform(0.08, 0.14)) * push_dir[:2]
    start_xy[0] = float(np.clip(start_xy[0], 0.34, 0.64))
    start_xy[1] = float(np.clip(start_xy[1], -0.32, 0.12))
    end_xy[0] = float(np.clip(end_xy[0], 0.34, 0.64))
    end_xy[1] = float(np.clip(end_xy[1], -0.32, 0.12))
    push_hand_z = float(rng.uniform(0.138, 0.146))  # Horizontal push height clearing tabletop cleanly

    target_w = float(rng.choice([0.004, 0.045, 0.075]))
    gripper.set_gripper_width(target_w, wait=True)

    waypoints = [
        (PrimitiveAction.APPROACH_OBJECT, np.array([start_xy[0], start_xy[1], 0.25]), 0.8),
        (PrimitiveAction.DESCEND_TO_GRASP, np.array([start_xy[0], start_xy[1], push_hand_z]), 0.6),
        (PrimitiveAction.CLOSE_GRIPPER, np.array([start_xy[0], start_xy[1], push_hand_z]), 0.25),
        (PrimitiveAction.MOVE_TO_TARGET, np.array([end_xy[0], end_xy[1], push_hand_z]), 1.1),
        (PrimitiveAction.RETREAT, np.array([end_xy[0], end_xy[1], 0.26]), 0.6),
    ]
    tcfg = TrajectoryConfig(dt=float(runner.model.opt.timestep))
    for prim, tgt_p, dur in waypoints:
        st_cur = read_robot_state(runner.model, runner.data, kinematics=kin)
        try:
            traj, _ = generate_cartesian_trajectory(
                start_position=st_cur.end_effector_position,
                target_position=tgt_p,
                start_qpos=st_cur.joint_positions,
                ik_solver=ik_solver,
                target_orientation=R_home,
                config=tcfg,
                duration=dur,
            )
        except Exception:
            break
        recorder.begin_segment(prim, subject_cube, target_gripper_width=target_w, optional_target_pose=tuple(float(v) for v in tgt_p))
        res = ctrl.execute_trajectory(
            traj,
            settle_steps=30,
            step_callback=lambda idx, d, tr=traj: recorder.record_step(
                tr.positions[idx] if idx < tr.num_steps else tr.positions[-1]
            ),
        )
        recorder.flush_segment()
        if not res.success:
            break


def _run_free_and_release_episode(
    runner: SimulationRunner,
    reader: OfflineSimulatorStateReader,
    recorder: _EpisodeStepBuffer,
    rng: np.random.Generator,
) -> None:
    """Execute free-space arm sweeps, gripper cycling, and elevated cube drops/settling."""
    kin = reader.kinematics
    ik_solver = DampedLeastSquaresIKSolver(runner.model, kinematics=kin)
    sm = SafetyMonitor(runner.model, kinematics=kin)
    ctrl = RobotController(runner.model, runner.data, kinematics=kin, safety_monitor=sm)
    gripper = GripperController(runner.model, runner.data, kinematics=kin)
    tcfg = TrajectoryConfig(dt=float(runner.model.opt.timestep))
    R_home = read_robot_state(runner.model, runner.data, kinematics=kin).end_effector_orientation.copy()

    # Drop two random cubes slightly above table or near each other to capture bouncing/settling.
    c1, c2 = rng.choice(CUBE_ORDER, size=2, replace=False)
    bx, by = float(rng.uniform(0.40, 0.56)), float(rng.uniform(-0.22, 0.06))
    runner.env.set_cube_pose(c1, (bx, by, float(rng.uniform(0.04, 0.09))))
    runner.env.set_cube_pose(c2, (bx + float(rng.uniform(-0.025, 0.025)), by + float(rng.uniform(-0.025, 0.025)), float(rng.uniform(0.08, 0.13))))

    for _ in range(3):
        tgt_p = np.array(
            [
                float(rng.uniform(0.35, 0.60)),
                float(rng.uniform(-0.25, 0.25)),
                float(rng.uniform(0.24, 0.55)),
            ]
        )
        st_cur = read_robot_state(runner.model, runner.data, kinematics=kin)
        try:
            traj, _ = generate_cartesian_trajectory(
                start_position=st_cur.end_effector_position,
                target_position=tgt_p,
                start_qpos=st_cur.joint_positions,
                ik_solver=ik_solver,
                target_orientation=R_home,
                config=tcfg,
                duration=0.8,
            )
        except Exception:
            continue
        w_cmd = float(rng.choice([0.0, 0.04, 0.08]))
        gripper.set_gripper_width(w_cmd, wait=False)
        recorder.begin_segment(
            PrimitiveAction.APPROACH_OBJECT,
            None,
            target_gripper_width=w_cmd,
            optional_target_pose=tuple(float(v) for v in tgt_p),
        )
        ctrl.execute_trajectory(
            traj,
            settle_steps=20,
            step_callback=lambda idx, d, tr=traj: recorder.record_step(
                tr.positions[idx] if idx < tr.num_steps else tr.positions[-1]
            ),
        )
        recorder.flush_segment()


def collect_world_model_dataset(
    config: DataCollectionConfig | None = None,
    output_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Generate genuine MuJoCo physics transition dataset and save under ``artifacts/stage6/dataset/``."""
    cfg = config or DataCollectionConfig.from_json()
    out_dir = (
        Path(output_dir).resolve()
        if output_dir is not None
        else (PathConfig().root_dir / "artifacts" / "stage6" / "dataset").resolve()
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(cfg.seed)
    sim_cfg = load_stage1_config(root_dir=PathConfig().root_dir)
    t_start = time.perf_counter()

    all_states_t: list[np.ndarray] = []
    all_actions_t: list[np.ndarray] = []
    all_states_next: list[np.ndarray] = []
    all_cube_pos_t: list[np.ndarray] = []
    all_cube_vel_t: list[np.ndarray] = []
    all_cube_vis_t: list[np.ndarray] = []
    all_cube_pos_next: list[np.ndarray] = []
    all_cube_vel_next: list[np.ndarray] = []
    all_cube_vis_next: list[np.ndarray] = []
    all_ep_ids: list[int] = []
    all_ep_cats: list[str] = []
    all_act_cats: list[str] = []
    all_contacts: list[bool] = []
    all_ts_t: list[float] = []
    all_ts_next: list[float] = []

    episode_summaries: list[dict[str, Any]] = []
    ep_id = 0

    episode_plan: list[str] = (
        ["pick_place"] * cfg.num_pick_place_episodes
        + ["multi_object"] * cfg.num_multi_object_episodes
        + ["push_contact"] * cfg.num_push_contact_episodes
        + ["free_and_release"] * cfg.num_free_and_release_episodes
    )

    def append_transitions(ep_idx: int, category: str, trans: list[tuple[WorldState, RobotAction, WorldState, bool]], meta: dict[str, Any]) -> None:
        nonlocal episode_summaries
        for st, act, sn, contact in trans:
            all_states_t.append(StateFeatureEncoder.encode(st))
            all_actions_t.append(ActionEncoder.encode(act))
            all_states_next.append(StateFeatureEncoder.encode(sn))

            mt = st.object_map()
            mn = sn.object_map()
            all_cube_pos_t.append(np.array([mt[c].position_world for c in CUBE_ORDER], dtype=np.float32))
            all_cube_vel_t.append(np.array([mt[c].linear_velocity for c in CUBE_ORDER], dtype=np.float32))
            all_cube_vis_t.append(st.visibility_mask(CUBE_ORDER))
            all_cube_pos_next.append(np.array([mn[c].position_world for c in CUBE_ORDER], dtype=np.float32))
            all_cube_vel_next.append(np.array([mn[c].linear_velocity for c in CUBE_ORDER], dtype=np.float32))
            all_cube_vis_next.append(sn.visibility_mask(CUBE_ORDER))
            all_ep_ids.append(ep_idx)
            all_ep_cats.append(category)
            all_act_cats.append(act.primitive_action.value)  # type: ignore[union-attr]
            all_contacts.append(bool(contact))
            all_ts_t.append(float(st.timestamp))
            all_ts_next.append(float(sn.timestamp))

        episode_summaries.append(
            {
                "episode_id": ep_idx,
                "category": category,
                "num_transitions": len(trans),
                "contact_transitions": sum(1 for _, _, _, c in trans if c),
                **meta,
            }
        )

    for ep_cat in episode_plan:
        runner = SimulationRunner(config=sim_cfg)
        runner.reset()

        mass_scale, fric_scale = (1.0, 1.0)
        if cfg.enable_domain_randomization and (ep_id % 2 == 1):
            mass_scale, fric_scale = _apply_temporary_domain_randomization(
                runner.model, rng, cfg.mass_scale_range, cfg.friction_scale_range
            )

        positions = _sample_reachable_tabletop_positions(rng, count=4)
        for cid, pos in zip(CUBE_ORDER, positions):
            runner.env.set_cube_pose(cid, pos)
        runner.run_headless(num_steps=80)

        reader = OfflineSimulatorStateReader(runner.model)
        recorder = _EpisodeStepBuffer(
            runner.model,
            runner.data,
            reader,
            steps_per_horizon=cfg.steps_per_horizon,
            sample_stride_steps=cfg.sample_stride_steps,
            horizon_s=cfg.horizon_s,
        )

        if ep_cat == "pick_place":
            subj = str(rng.choice(CUBE_ORDER))
            tgt_candidates = _sample_reachable_tabletop_positions(rng, count=2)
            tgt = tgt_candidates[0]
            # Mix tabletop target vs container single slot vs stack
            mode = ep_id % 3
            yaw = 0.0
            if mode == 1:
                slot_dx = float(rng.choice([-0.041, 0.041]))
                slot_dy = float(rng.choice([-0.041, 0.041]))
                tgt = (0.48 + slot_dx, 0.28 + slot_dy, 0.035)
                yaw = GraspPlanner.compute_container_placement_yaw(tgt[:2], (0.48, 0.28))
            elif mode == 2:
                other = str(rng.choice([c for c in CUBE_ORDER if c != subj]))
                other_p = reader.read_world_state(runner.data).get_object(other).position_world  # type: ignore[union-attr]
                tgt = (other_p[0], other_p[1], other_p[2] + 0.050)
            ok = _execute_instrumented_pick_place(runner, reader, recorder, subj, tgt, place_yaw_rad=yaw)
            meta = {"subject": subj, "success": ok, "mass_scale": round(mass_scale, 3), "friction_scale": round(fric_scale, 3)}

        elif ep_cat == "multi_object":
            slots = [
                (0.48 - 0.041, 0.28 - 0.041, 0.035),
                (0.48 + 0.041, 0.28 - 0.041, 0.035),
                (0.48 - 0.041, 0.28 + 0.041, 0.035),
                (0.48 + 0.041, 0.28 + 0.041, 0.035),
            ]
            order = list(rng.permutation(CUBE_ORDER))
            ok_count = 0
            for cid, slot in zip(order[:3], slots[:3]):
                yaw = GraspPlanner.compute_container_placement_yaw(slot[:2], (0.48, 0.28))
                if _execute_instrumented_pick_place(runner, reader, recorder, str(cid), slot, place_yaw_rad=yaw):
                    ok_count += 1
            meta = {"placed": ok_count, "mass_scale": round(mass_scale, 3), "friction_scale": round(fric_scale, 3)}

        elif ep_cat == "push_contact":
            # Place a second cube nearby on some episodes to trigger cube-cube collisions.
            cubes = list(rng.permutation(CUBE_ORDER))
            c1, c2 = str(cubes[0]), str(cubes[1])
            p1 = np.array(reader.read_world_state(runner.data).get_object(c1).position_world)  # type: ignore[union-attr]
            if ep_id % 2 == 0:
                offset = np.array([float(rng.uniform(-0.08, 0.08)), float(rng.uniform(-0.08, 0.08)), 0.0])
                if np.linalg.norm(offset[:2]) < 0.058:
                    offset[:2] = [0.065, 0.0]
                target_c2 = np.clip(p1 + offset, [0.35, -0.30, 0.025], [0.61, 0.10, 0.025])
                runner.env.set_cube_pose(c2, target_c2)
                runner.run_headless(num_steps=30)
            _run_push_episode(runner, reader, recorder, rng, c1)
            meta = {"subject": c1, "mass_scale": round(mass_scale, 3), "friction_scale": round(fric_scale, 3)}

        else:  # free_and_release
            _run_free_and_release_episode(runner, reader, recorder, rng)
            meta = {"mass_scale": round(mass_scale, 3), "friction_scale": round(fric_scale, 3)}

        trans = recorder.build_transitions()
        append_transitions(ep_id, ep_cat, trans, meta)
        logger.info(
            "Episode %d (%s): collected %d transitions (%d with contact)",
            ep_id,
            ep_cat,
            len(trans),
            episode_summaries[-1]["contact_transitions"],
        )
        ep_id += 1

    npz_path = out_dir / "transitions.npz"
    meta_path = out_dir / "dataset_metadata.json"

    np.savez_compressed(
        npz_path,
        state_t=np.stack(all_states_t, axis=0),
        action_t=np.stack(all_actions_t, axis=0),
        state_next=np.stack(all_states_next, axis=0),
        cube_pos_t=np.stack(all_cube_pos_t, axis=0),
        cube_vel_t=np.stack(all_cube_vel_t, axis=0),
        cube_vis_t=np.stack(all_cube_vis_t, axis=0),
        cube_pos_next=np.stack(all_cube_pos_next, axis=0),
        cube_vel_next=np.stack(all_cube_vel_next, axis=0),
        cube_vis_next=np.stack(all_cube_vis_next, axis=0),
        episode_ids=np.asarray(all_ep_ids, dtype=np.int32),
        episode_categories=np.asarray(all_ep_cats),
        action_categories=np.asarray(all_act_cats),
        contact_flags=np.asarray(all_contacts, dtype=bool),
        timestamps_t=np.asarray(all_ts_t, dtype=np.float64),
        timestamps_next=np.asarray(all_ts_next, dtype=np.float64),
    )

    act_counts: dict[str, int] = {}
    for ac in all_act_cats:
        act_counts[ac] = act_counts.get(ac, 0) + 1
    ep_cat_counts: dict[str, int] = {}
    for ec in all_ep_cats:
        ep_cat_counts[ec] = ep_cat_counts.get(ec, 0) + 1

    elapsed_s = time.perf_counter() - t_start
    metadata: dict[str, Any] = {
        "schema_version": WORLD_MODEL_SCHEMA_VERSION,
        "provenance": (
            "Offline supervised physics transitions recorded strictly from MuJoCo rigid-body simulation "
            "using Franka Panda actuation, OfflineSimulatorStateReader, and temporary in-memory domain randomization."
        ),
        "dataset_path": str(npz_path),
        "total_transitions": len(all_ep_ids),
        "num_episodes": len(episode_summaries),
        "contact_transitions": int(sum(1 for c in all_contacts if c)),
        "horizon_s": cfg.horizon_s,
        "steps_per_horizon": cfg.steps_per_horizon,
        "sample_stride_steps": cfg.sample_stride_steps,
        "seed": cfg.seed,
        "collection_duration_s": round(elapsed_s, 2),
        "action_category_counts": act_counts,
        "episode_category_counts": ep_cat_counts,
        "config": asdict(cfg),
        "episodes": episode_summaries,
    }
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata
