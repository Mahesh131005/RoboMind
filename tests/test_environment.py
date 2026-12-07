"""Stage 0 foundation verification tests for RoboMind AI."""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import pytest

from configs import (
    CameraConfig,
    ConfigurationError,
    LoggingConfig,
    PathConfig,
    RoboMindConfig,
    RobotConfig,
    SimulationConfig,
    configure_logging,
    load_config,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent

REQUIRED_DIRECTORIES = (
    "assets",
    "assets/robots",
    "assets/environments",
    "assets/textures",
    "configs",
    "simulation",
    "perception",
    "language",
    "planning",
    "robotics",
    "world_model",
    "verification",
    "dashboard",
    "scripts",
    "tests",
    "docs",
)

PYTHON_PACKAGES = (
    "configs",
    "simulation",
    "perception",
    "language",
    "planning",
    "robotics",
    "world_model",
    "verification",
    "dashboard",
    "tests",
)


def test_python_environment() -> None:
    """Verify Python 3.11 is active and running from the project .venv when present."""
    assert sys.version_info[:2] == (3, 11), (
        f"Expected Python 3.11, got {sys.version_info.major}.{sys.version_info.minor}"
    )
    venv_dir = PROJECT_ROOT / ".venv"
    if venv_dir.exists():
        assert Path(sys.prefix).resolve() == venv_dir.resolve()


@pytest.mark.parametrize("package_name", ["mujoco", "numpy", "pytest"])
def test_required_dependencies_importable(package_name: str) -> None:
    """Verify all Stage 0 dependencies can be imported."""
    module = importlib.import_module(package_name)
    assert module is not None


def test_mujoco_and_numpy_basic_functionality() -> None:
    """Verify MuJoCo can compile a minimal MJCF model and step physics with NumPy."""
    import mujoco
    import numpy as np

    mjcf = """
    <mujoco model="stage0_smoke">
      <worldbody>
        <body name="box" pos="0 0 1">
          <freejoint/>
          <geom type="box" size="0.1 0.1 0.1" mass="1.0"/>
        </body>
      </worldbody>
    </mujoco>
    """
    model = mujoco.MjModel.from_xml_string(mjcf)
    data = mujoco.MjData(model)
    mujoco.mj_step(model, data)

    assert np.isfinite(data.qpos).all()
    assert data.time > 0.0


@pytest.mark.parametrize("rel_dir", REQUIRED_DIRECTORIES)
def test_required_directories_exist(rel_dir: str) -> None:
    """Verify every required Stage 0 directory exists."""
    target = PROJECT_ROOT / rel_dir
    assert target.is_dir(), f"Missing required directory: {target}"


@pytest.mark.parametrize("package_name", PYTHON_PACKAGES)
def test_project_packages_importable(package_name: str) -> None:
    """Verify all RoboMind AI Python packages are importable."""
    module = importlib.import_module(package_name)
    assert module is not None


def test_default_configuration_loads() -> None:
    """Verify centralized configuration loads from default_config.json and resolves paths."""
    config = load_config(root_dir=PROJECT_ROOT)

    assert isinstance(config, RoboMindConfig)
    assert config.paths.root_dir == PROJECT_ROOT.resolve()
    assert config.paths.assets_dir == (PROJECT_ROOT / "assets").resolve()
    assert config.simulation.backend == "mujoco"
    assert config.simulation.timestep == pytest.approx(0.002)
    assert config.camera.width == 640
    assert config.camera.height == 480
    assert config.robot.name == "franka_panda_sim"
    assert config.resolve_robot_model_path() == (PROJECT_ROOT / "assets" / "robots" / "panda.xml").resolve()
    assert config.resolve_scene_model_path() == (
        PROJECT_ROOT / "assets" / "environments" / "tabletop_scene.xml"
    ).resolve()


def test_configuration_json_round_trip(tmp_path: Path) -> None:
    """Verify configuration serializes cleanly and reloads from a custom JSON file."""
    custom_payload = {
        "simulation": {"timestep": 0.004, "headless": False, "seed": 7},
        "camera": {"camera_name": "wrist_cam", "width": 320, "height": 240, "fps": 60},
        "robot": {"name": "ur5e_sim", "control_mode": "velocity", "home_qpos": [0.0] * 7},
        "logging": {"level": "DEBUG", "log_to_file": False},
    }
    config_file = tmp_path / "custom_config.json"
    config_file.write_text(json.dumps(custom_payload), encoding="utf-8")

    loaded = load_config(config_path=config_file, root_dir=PROJECT_ROOT)
    assert loaded.simulation.timestep == pytest.approx(0.004)
    assert loaded.simulation.headless is False
    assert loaded.camera.camera_name == "wrist_cam"
    assert loaded.robot.control_mode == "velocity"
    assert loaded.logging.level == "DEBUG"

    serialized = loaded.to_dict()
    assert serialized["paths"]["root_dir"] == str(PROJECT_ROOT.resolve())


def test_configuration_validation_rejects_invalid_values() -> None:
    """Verify invalid configuration fields raise ConfigurationError."""
    with pytest.raises(ConfigurationError):
        SimulationConfig(timestep=-0.01).validate()

    with pytest.raises(ConfigurationError):
        CameraConfig(width=0, height=480).validate()

    with pytest.raises(ConfigurationError):
        RobotConfig(control_mode="invalid_mode").validate()

    with pytest.raises(ConfigurationError):
        LoggingConfig(level="TRACE").validate()


def test_logging_configuration(tmp_path: Path) -> None:
    """Verify logging setup creates a logger and optional file handler using PathConfig."""
    paths = PathConfig(root_dir=tmp_path)
    log_cfg = LoggingConfig(level="INFO", log_to_file=True, log_filename="test_stage0.log")
    logger = configure_logging(log_cfg, paths=paths)

    logger.info("Stage 0 logging verification")
    for handler in logger.root.handlers:
        handler.flush()

    assert (paths.logs_dir / "test_stage0.log").is_file()
