"""Simulation stepping, safe actuator control, headless execution, and interactive viewer."""

from __future__ import annotations

import logging
import time
from typing import Callable, Sequence

import mujoco
import mujoco.viewer
import numpy as np

from configs import RoboMindConfig
from simulation.environment import DEFAULT_OVERVIEW_CAMERA, RoboMindEnvironment, SimulationState
from simulation.model_loader import load_stage1_config, validate_numerical_state

logger = logging.getLogger("robomind.simulation.runner")


class SimulationError(RuntimeError):
    """Raised when physics stepping encounters invalid numerical state or control errors."""


class SimulationRunner:
    """Executes MuJoCo simulation steps with safe actuator bounds and viewer support."""

    def __init__(
        self,
        env: RoboMindEnvironment | None = None,
        config: RoboMindConfig | None = None,
    ) -> None:
        self.config: RoboMindConfig = config or load_stage1_config()
        self.env: RoboMindEnvironment = env or RoboMindEnvironment(config=self.config)
        self.model: mujoco.MjModel = self.env.model
        self.data: mujoco.MjData = self.env.data

    @property
    def timestep(self) -> float:
        """Return the physics integration timestep in seconds."""
        return float(self.model.opt.timestep)

    @property
    def simulation_time(self) -> float:
        """Return current simulated elapsed time in seconds."""
        return float(self.data.time)

    def _validate_step(self) -> None:
        try:
            validate_numerical_state(self.model, self.data)
        except Exception as exc:
            raise SimulationError(
                f"Numerical instability detected at t={self.simulation_time:.4f}s: {exc}"
            ) from exc

    def step(self, num_steps: int = 1) -> SimulationState:
        """Advance physics by ``num_steps`` MuJoCo steps and validate numerical stability."""
        if num_steps < 1:
            raise ValueError(f"num_steps must be >= 1, got {num_steps}")

        for _ in range(num_steps):
            mujoco.mj_step(self.model, self.data)
            self.env.step_count += 1

        self._validate_step()
        return self.env.get_state()

    def step_for_duration(self, seconds: float) -> SimulationState:
        """Advance simulation by approximately ``seconds`` of simulated time."""
        if seconds <= 0.0:
            raise ValueError(f"seconds must be positive, got {seconds}")
        num_steps = max(1, int(round(seconds / self.timestep)))
        return self.step(num_steps=num_steps)

    def set_arm_joint_targets(
        self,
        targets: Sequence[float] | np.ndarray,
        clamp: bool = True,
    ) -> np.ndarray:
        """Set position targets for all 7 arm actuators, enforcing actuator ctrlrange."""
        arr = np.asarray(targets, dtype=np.float64)
        expected = len(self.env.robot.arm_actuator_ids)
        if arr.shape != (expected,):
            raise ValueError(f"Expected {expected} arm targets, got shape {arr.shape}")
        if not np.isfinite(arr).all():
            raise ValueError("Arm joint targets must all be finite")

        applied = np.empty(expected, dtype=np.float64)
        for i, (aid, (low, high)) in enumerate(
            zip(self.env.robot.arm_actuator_ids, self.env.robot.arm_ctrl_ranges)
        ):
            val = float(arr[i])
            if clamp:
                val = float(np.clip(val, low, high))
            elif not (low <= val <= high):
                raise ValueError(
                    f"Actuator {self.env.robot.arm_actuator_names[i]} target {val:.4f} "
                    f"outside valid range [{low:.4f}, {high:.4f}]"
                )
            self.data.ctrl[aid] = val
            applied[i] = val
        return applied

    def set_single_arm_joint_target(
        self,
        joint_index: int,
        target: float,
        clamp: bool = True,
    ) -> float:
        """Set a single arm actuator target by 0-based index (0..6) within ctrlrange."""
        if not (0 <= joint_index < len(self.env.robot.arm_actuator_ids)):
            raise IndexError(f"joint_index must be in 0..6, got {joint_index}")
        if not np.isfinite(target):
            raise ValueError(f"Target must be finite, got {target}")

        aid = self.env.robot.arm_actuator_ids[joint_index]
        low, high = self.env.robot.arm_ctrl_ranges[joint_index]
        val = float(target)
        if clamp:
            val = float(np.clip(val, low, high))
        elif not (low <= val <= high):
            raise ValueError(
                f"Joint {joint_index} target {val:.4f} outside range [{low:.4f}, {high:.4f}]"
            )
        self.data.ctrl[aid] = val
        return val

    def set_gripper_target(self, target: float, clamp: bool = True) -> float:
        """Set gripper actuator target within its valid ctrlrange [0, 255]."""
        if not np.isfinite(target):
            raise ValueError(f"Gripper target must be finite, got {target}")
        aid = self.env.robot.gripper_actuator_id
        low, high = self.env.robot.gripper_ctrl_range
        val = float(target)
        if clamp:
            val = float(np.clip(val, low, high))
        elif not (low <= val <= high):
            raise ValueError(f"Gripper target {val:.4f} outside range [{low:.4f}, {high:.4f}]")
        self.data.ctrl[aid] = val
        return val

    def hold_home_position(self) -> None:
        """Set all robot actuators back to the official home keyframe control values."""
        robot_ctrl_ids = (*self.env.robot.arm_actuator_ids, self.env.robot.gripper_actuator_id)
        for aid, val in zip(robot_ctrl_ids, self.env.robot.home_ctrl):
            self.data.ctrl[aid] = val

    def reset(self) -> SimulationState:
        """Reset environment and step count to home keyframe."""
        return self.env.reset()

    def run_headless(self, num_steps: int = 250) -> SimulationState:
        """Run the simulation headlessly for ``num_steps`` steps and return the final state."""
        logger.info("Starting headless simulation for %d steps", num_steps)
        state = self.step(num_steps=num_steps)
        logger.info(
            "Headless simulation finished at t=%.3fs (steps=%d, finite=%s)",
            state.time,
            state.step_count,
            state.is_finite,
        )
        return state

    def launch_viewer(
        self,
        on_step: Callable[[SimulationRunner], None] | None = None,
        camera_name: str = DEFAULT_OVERVIEW_CAMERA,
        use_fixed_camera: bool = False,
        realtime: bool = True,
        max_duration_seconds: float | None = None,
    ) -> None:
        """Launch the interactive MuJoCo passive viewer with free camera interaction.

        By default, initializes a free interactive camera aligned with the scene's
        ``overview`` viewpoint so the user can immediately orbit, pan, and zoom.
        Handles viewer closure and KeyboardInterrupt gracefully.
        """
        logger.info("Launching interactive MuJoCo viewer (camera=%s)", camera_name)
        cam_id = self.env.get_camera_id(camera_name)
        start_wall = time.perf_counter()

        try:
            with mujoco.viewer.launch_passive(self.model, self.data) as viewer:
                with viewer.lock():
                    if use_fixed_camera:
                        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
                        viewer.cam.fixedcamid = cam_id
                    else:
                        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
                        viewer.cam.lookat[:] = [0.35, 0.02, 0.30]
                        viewer.cam.distance = 1.97
                        viewer.cam.azimuth = -40.9
                        viewer.cam.elevation = -24.6

                while viewer.is_running():
                    if max_duration_seconds is not None and (
                        time.perf_counter() - start_wall >= max_duration_seconds
                    ):
                        break

                    step_start = time.perf_counter()
                    with viewer.lock():
                        if on_step is not None:
                            on_step(self)
                        self.step(num_steps=1)

                    viewer.sync()

                    if realtime:
                        remaining = self.timestep - (time.perf_counter() - step_start)
                        if remaining > 0:
                            time.sleep(remaining)
        except KeyboardInterrupt:
            logger.info("Interactive viewer interrupted by user")
        finally:
            logger.info("Interactive viewer closed cleanly at t=%.3fs", self.simulation_time)
