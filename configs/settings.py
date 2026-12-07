"""Centralized configuration system for RoboMind AI.

All filesystem paths are resolved dynamically via ``pathlib.Path`` relative to
the project root so no machine-specific paths are hardcoded.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


class ConfigurationError(ValueError):
    """Raised when configuration values are invalid or cannot be loaded."""


def resolve_project_root(root_dir: Path | str | None = None) -> Path:
    """Resolve the RoboMind AI project root directory.

    Precedence: explicit ``root_dir`` argument -> ``ROBOMIND_ROOT`` env var ->
    parent of the ``configs`` package directory.
    """
    if root_dir is not None:
        return Path(root_dir).expanduser().resolve()

    env_root = os.environ.get("ROBOMIND_ROOT")
    if env_root:
        return Path(env_root).expanduser().resolve()

    return Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class PathConfig:
    """Filesystem layout resolved relative to the project root."""

    root_dir: Path = field(default_factory=resolve_project_root)

    def __post_init__(self) -> None:
        object.__setattr__(self, "root_dir", Path(self.root_dir).expanduser().resolve())

    @property
    def assets_dir(self) -> Path:
        return self.root_dir / "assets"

    @property
    def robots_dir(self) -> Path:
        return self.assets_dir / "robots"

    @property
    def environments_dir(self) -> Path:
        return self.assets_dir / "environments"

    @property
    def textures_dir(self) -> Path:
        return self.assets_dir / "textures"

    @property
    def configs_dir(self) -> Path:
        return self.root_dir / "configs"

    @property
    def scripts_dir(self) -> Path:
        return self.root_dir / "scripts"

    @property
    def tests_dir(self) -> Path:
        return self.root_dir / "tests"

    @property
    def docs_dir(self) -> Path:
        return self.root_dir / "docs"

    @property
    def logs_dir(self) -> Path:
        return self.root_dir / "logs"

    def resolve_asset(self, relative_path: str | Path) -> Path:
        """Resolve a path relative to ``assets_dir`` unless already absolute."""
        candidate = Path(relative_path)
        if candidate.is_absolute():
            return candidate
        return (self.assets_dir / candidate).resolve()

    def to_dict(self) -> dict[str, str]:
        return {
            "root_dir": str(self.root_dir),
            "assets_dir": str(self.assets_dir),
            "robots_dir": str(self.robots_dir),
            "environments_dir": str(self.environments_dir),
            "textures_dir": str(self.textures_dir),
            "configs_dir": str(self.configs_dir),
            "scripts_dir": str(self.scripts_dir),
            "tests_dir": str(self.tests_dir),
            "docs_dir": str(self.docs_dir),
            "logs_dir": str(self.logs_dir),
        }


@dataclass
class SimulationConfig:
    """Physics and simulation runtime parameters for MuJoCo."""

    backend: str = "mujoco"
    timestep: float = 0.002
    gravity: tuple[float, float, float] = (0.0, 0.0, -9.81)
    solver_iterations: int = 50
    max_episode_steps: int = 1000
    control_substeps: int = 10
    headless: bool = True
    seed: int = 42
    scene_model: str = "environments/tabletop_scene.xml"

    def validate(self) -> None:
        if self.backend != "mujoco":
            raise ConfigurationError(f"Unsupported simulation backend: {self.backend!r}")
        if self.timestep <= 0.0:
            raise ConfigurationError(f"Simulation timestep must be positive, got {self.timestep}")
        if len(self.gravity) != 3:
            raise ConfigurationError("Gravity must be a 3-element (x, y, z) vector")
        if self.solver_iterations < 1:
            raise ConfigurationError("solver_iterations must be >= 1")
        if self.max_episode_steps < 1:
            raise ConfigurationError("max_episode_steps must be >= 1")
        if self.control_substeps < 1:
            raise ConfigurationError("control_substeps must be >= 1")


@dataclass
class CameraConfig:
    """Virtual RGB-D camera configuration for simulation rendering."""

    camera_name: str = "overhead_rgb"
    width: int = 640
    height: int = 480
    fps: int = 30
    fov_deg: float = 45.0
    near_clip: float = 0.05
    far_clip: float = 10.0
    capture_rgb: bool = True
    capture_depth: bool = True

    def validate(self) -> None:
        if not self.camera_name.strip():
            raise ConfigurationError("camera_name must not be empty")
        if self.width <= 0 or self.height <= 0:
            raise ConfigurationError(
                f"Camera resolution must be positive, got {self.width}x{self.height}"
            )
        if self.fps <= 0:
            raise ConfigurationError(f"Camera fps must be positive, got {self.fps}")
        if not (0.0 < self.fov_deg < 180.0):
            raise ConfigurationError(f"Camera fov_deg must be in (0, 180), got {self.fov_deg}")
        if self.near_clip <= 0.0 or self.far_clip <= self.near_clip:
            raise ConfigurationError(
                f"Invalid camera clip planes: near={self.near_clip}, far={self.far_clip}"
            )


@dataclass
class RobotConfig:
    """Simulated robotic manipulator configuration."""

    name: str = "franka_panda_sim"
    model_path: str = "robots/panda.xml"
    end_effector_site: str = "ee_site"
    arm_joint_names: tuple[str, ...] = (
        "joint1",
        "joint2",
        "joint3",
        "joint4",
        "joint5",
        "joint6",
        "joint7",
    )
    gripper_joint_names: tuple[str, ...] = ("finger_joint1", "finger_joint2")
    control_mode: str = "position"
    max_joint_velocity: float = 1.5
    home_qpos: tuple[float, ...] = (0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785)

    def validate(self) -> None:
        if not self.name.strip():
            raise ConfigurationError("Robot name must not be empty")
        if self.control_mode not in {"position", "velocity", "torque"}:
            raise ConfigurationError(f"Unsupported robot control_mode: {self.control_mode!r}")
        if self.max_joint_velocity <= 0.0:
            raise ConfigurationError("max_joint_velocity must be positive")
        if len(self.home_qpos) != len(self.arm_joint_names):
            raise ConfigurationError(
                "home_qpos length must match arm_joint_names length "
                f"({len(self.home_qpos)} != {len(self.arm_joint_names)})"
            )


@dataclass
class LoggingConfig:
    """Application-wide logging configuration."""

    level: str = "INFO"
    log_to_file: bool = False
    log_filename: str = "robomind.log"
    log_format: str = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
    date_format: str = "%Y-%m-%d %H:%M:%S"

    def validate(self) -> None:
        valid_levels = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        if self.level.upper() not in valid_levels:
            raise ConfigurationError(
                f"Invalid log level {self.level!r}; expected one of {sorted(valid_levels)}"
            )
        if not self.log_filename.strip():
            raise ConfigurationError("log_filename must not be empty")


@dataclass
class RoboMindConfig:
    """Top-level configuration container for RoboMind AI."""

    paths: PathConfig = field(default_factory=PathConfig)
    simulation: SimulationConfig = field(default_factory=SimulationConfig)
    camera: CameraConfig = field(default_factory=CameraConfig)
    robot: RobotConfig = field(default_factory=RobotConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Validate all configuration sections."""
        self.simulation.validate()
        self.camera.validate()
        self.robot.validate()
        self.logging.validate()

    def resolve_robot_model_path(self) -> Path:
        """Return the resolved filesystem path for the configured robot model."""
        return self.paths.resolve_asset(self.robot.model_path)

    def resolve_scene_model_path(self) -> Path:
        """Return the resolved filesystem path for the configured simulation scene."""
        return self.paths.resolve_asset(self.simulation.scene_model)

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a plain JSON-compatible dictionary."""
        return {
            "paths": self.paths.to_dict(),
            "simulation": asdict(self.simulation),
            "camera": asdict(self.camera),
            "robot": asdict(self.robot),
            "logging": asdict(self.logging),
        }

    @classmethod
    def from_dict(
        cls,
        data: dict[str, Any],
        root_dir: Path | str | None = None,
    ) -> RoboMindConfig:
        """Construct a validated configuration from a dictionary."""
        if not isinstance(data, dict):
            raise ConfigurationError("Configuration payload must be a JSON object")

        sim_data = dict(data.get("simulation", {}))
        if "gravity" in sim_data:
            sim_data["gravity"] = tuple(sim_data["gravity"])

        robot_data = dict(data.get("robot", {}))
        for tuple_field in ("arm_joint_names", "gripper_joint_names", "home_qpos"):
            if tuple_field in robot_data:
                robot_data[tuple_field] = tuple(robot_data[tuple_field])

        cam_data = dict(data.get("camera", {}))
        log_data = dict(data.get("logging", {}))

        try:
            return cls(
                paths=PathConfig(root_dir=resolve_project_root(root_dir)),
                simulation=SimulationConfig(**sim_data),
                camera=CameraConfig(**cam_data),
                robot=RobotConfig(**robot_data),
                logging=LoggingConfig(**log_data),
            )
        except TypeError as exc:
            raise ConfigurationError(f"Unexpected configuration field: {exc}") from exc

    @classmethod
    def from_json(
        cls,
        config_path: Path | str,
        root_dir: Path | str | None = None,
    ) -> RoboMindConfig:
        """Load and validate configuration from a JSON file."""
        path = Path(config_path).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"Configuration file not found: {path}")
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ConfigurationError(f"Invalid JSON in {path}: {exc}") from exc
        return cls.from_dict(payload, root_dir=root_dir)


def configure_logging(config: LoggingConfig, paths: PathConfig | None = None) -> logging.Logger:
    """Configure root logging according to ``LoggingConfig`` and return the package logger."""
    config.validate()
    level = getattr(logging, config.level.upper())
    handlers: list[logging.Handler] = [logging.StreamHandler()]

    if config.log_to_file:
        active_paths = paths or PathConfig()
        active_paths.logs_dir.mkdir(parents=True, exist_ok=True)
        log_file = active_paths.logs_dir / config.log_filename
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))

    logging.basicConfig(
        level=level,
        format=config.log_format,
        datefmt=config.date_format,
        handlers=handlers,
        force=True,
    )
    return logging.getLogger("robomind")


def load_config(
    config_path: Path | str | None = None,
    root_dir: Path | str | None = None,
) -> RoboMindConfig:
    """Load RoboMind AI configuration from a JSON file or the default config if present."""
    paths = PathConfig(root_dir=resolve_project_root(root_dir))
    target_path = Path(config_path) if config_path is not None else paths.configs_dir / "default_config.json"

    if config_path is not None or target_path.is_file():
        return RoboMindConfig.from_json(target_path, root_dir=paths.root_dir)

    return RoboMindConfig(paths=paths)
