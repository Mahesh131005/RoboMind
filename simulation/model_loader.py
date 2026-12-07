"""MJCF model loading, asset validation, and Franka Panda initialization."""

from __future__ import annotations

import logging
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from configs import PathConfig, RoboMindConfig, load_config

logger = logging.getLogger("robomind.simulation.model_loader")

DEFAULT_STAGE1_SCENE = Path("environments/robomind_scene.xml")
DEFAULT_PANDA_DIR = Path("robots/franka_emika_panda")

ARM_JOINT_NAMES: tuple[str, ...] = (
    "joint1",
    "joint2",
    "joint3",
    "joint4",
    "joint5",
    "joint6",
    "joint7",
)
FINGER_JOINT_NAMES: tuple[str, ...] = ("finger_joint1", "finger_joint2")
ARM_ACTUATOR_NAMES: tuple[str, ...] = (
    "actuator1",
    "actuator2",
    "actuator3",
    "actuator4",
    "actuator5",
    "actuator6",
    "actuator7",
)
GRIPPER_ACTUATOR_NAME = "actuator8"


class ModelLoadError(RuntimeError):
    """Raised when a MuJoCo model or its assets cannot be loaded or initialized."""


@dataclass(frozen=True)
class RobotMetadata:
    """Joint, actuator, limit, and keyframe metadata queried from MjModel."""

    arm_joint_names: tuple[str, ...]
    arm_joint_ids: tuple[int, ...]
    arm_qpos_indices: tuple[int, ...]
    arm_joint_limits: tuple[tuple[float, float], ...]
    finger_joint_names: tuple[str, ...]
    finger_joint_ids: tuple[int, ...]
    finger_qpos_indices: tuple[int, ...]
    finger_joint_limits: tuple[tuple[float, float], ...]
    arm_actuator_names: tuple[str, ...]
    arm_actuator_ids: tuple[int, ...]
    arm_ctrl_ranges: tuple[tuple[float, float], ...]
    gripper_actuator_name: str
    gripper_actuator_id: int
    gripper_ctrl_range: tuple[float, float]
    home_keyframe_id: int
    home_arm_qpos: tuple[float, ...]
    home_finger_qpos: tuple[float, ...]
    home_ctrl: tuple[float, ...]


@dataclass
class LoadedSimulation:
    """Container holding an initialized MuJoCo model, data, and robot metadata."""

    model: mujoco.MjModel
    data: mujoco.MjData
    scene_path: Path
    robot: RobotMetadata


def load_stage1_config(root_dir: Path | str | None = None) -> RoboMindConfig:
    """Load the Stage 1 configuration if present, falling back to Stage 1 defaults."""
    paths = PathConfig(root_dir=root_dir) if root_dir is not None else PathConfig()
    stage1_cfg_path = paths.configs_dir / "stage1_config.json"
    if stage1_cfg_path.is_file():
        return load_config(config_path=stage1_cfg_path, root_dir=paths.root_dir)
    cfg = load_config(root_dir=paths.root_dir)
    cfg.simulation.scene_model = str(DEFAULT_STAGE1_SCENE)
    cfg.robot.model_path = str(DEFAULT_PANDA_DIR / "panda.xml")
    cfg.camera.camera_name = "overview"
    return cfg


def resolve_scene_path(
    scene_path: Path | str | None = None,
    config: RoboMindConfig | None = None,
) -> Path:
    """Resolve the absolute filesystem path to a MuJoCo MJCF scene file."""
    if scene_path is not None:
        candidate = Path(scene_path)
        if not candidate.is_absolute():
            active_cfg = config or load_stage1_config()
            # Resolve relative to project root if that exists, else relative to assets_dir.
            root_candidate = (active_cfg.paths.root_dir / candidate).resolve()
            if root_candidate.exists():
                candidate = root_candidate
            else:
                candidate = active_cfg.paths.resolve_asset(candidate)
        resolved = candidate.resolve()
    else:
        active_cfg = config or load_stage1_config()
        resolved = active_cfg.resolve_scene_model_path()

    if not resolved.is_file():
        raise ModelLoadError(f"MJCF scene file not found: {resolved}")
    return resolved


def verify_panda_assets(robot_dir: Path | None = None) -> list[Path]:
    """Verify upstream Franka Panda XML, license, README, and all referenced mesh files."""
    target_dir = (robot_dir or (PathConfig().assets_dir / DEFAULT_PANDA_DIR)).resolve()
    if not target_dir.is_dir():
        raise ModelLoadError(f"Franka Panda directory not found: {target_dir}")

    required_files = ("panda.xml", "scene.xml", "LICENSE", "README.md")
    for filename in required_files:
        file_path = target_dir / filename
        if not file_path.is_file():
            raise ModelLoadError(f"Missing required Panda model file: {file_path}")

    assets_subdir = target_dir / "assets"
    if not assets_subdir.is_dir():
        raise ModelLoadError(f"Missing Panda mesh directory: {assets_subdir}")

    panda_xml = target_dir / "panda.xml"
    try:
        tree = ET.parse(panda_xml)
    except ET.ParseError as exc:
        raise ModelLoadError(f"Invalid XML in {panda_xml}: {exc}") from exc

    verified_meshes: list[Path] = []
    missing_meshes: list[Path] = []
    for mesh_elem in tree.findall(".//mesh"):
        mesh_file = mesh_elem.attrib.get("file")
        if not mesh_file:
            continue
        mesh_path = assets_subdir / mesh_file
        if mesh_path.is_file():
            verified_meshes.append(mesh_path)
        else:
            missing_meshes.append(mesh_path)

    if missing_meshes:
        sample = ", ".join(str(p) for p in missing_meshes[:5])
        raise ModelLoadError(
            f"Missing {len(missing_meshes)} referenced Panda mesh files (e.g. {sample})"
        )

    logger.debug("Verified %d Panda mesh assets under %s", len(verified_meshes), assets_subdir)
    return verified_meshes


def _require_id(model: mujoco.MjModel, obj_type: mujoco.mjtObj, name: str, label: str) -> int:
    obj_id = mujoco.mj_name2id(model, obj_type, name)
    if obj_id < 0:
        raise ModelLoadError(f"Required {label} {name!r} not found in MuJoCo model")
    return int(obj_id)


def inspect_robot_metadata(model: mujoco.MjModel, keyframe_name: str = "home") -> RobotMetadata:
    """Inspect Franka Panda joint IDs, actuator IDs, limits, and home keyframe from MjModel."""
    arm_joint_ids = tuple(
        _require_id(model, mujoco.mjtObj.mjOBJ_JOINT, name, "arm joint")
        for name in ARM_JOINT_NAMES
    )
    arm_qpos_indices = tuple(int(model.jnt_qposadr[jid]) for jid in arm_joint_ids)
    arm_joint_limits = tuple(
        (float(model.jnt_range[jid, 0]), float(model.jnt_range[jid, 1]))
        for jid in arm_joint_ids
    )

    finger_joint_ids = tuple(
        _require_id(model, mujoco.mjtObj.mjOBJ_JOINT, name, "finger joint")
        for name in FINGER_JOINT_NAMES
    )
    finger_qpos_indices = tuple(int(model.jnt_qposadr[jid]) for jid in finger_joint_ids)
    finger_joint_limits = tuple(
        (float(model.jnt_range[jid, 0]), float(model.jnt_range[jid, 1]))
        for jid in finger_joint_ids
    )

    arm_actuator_ids = tuple(
        _require_id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name, "arm actuator")
        for name in ARM_ACTUATOR_NAMES
    )
    arm_ctrl_ranges = tuple(
        (float(model.actuator_ctrlrange[aid, 0]), float(model.actuator_ctrlrange[aid, 1]))
        for aid in arm_actuator_ids
    )

    gripper_actuator_id = _require_id(
        model, mujoco.mjtObj.mjOBJ_ACTUATOR, GRIPPER_ACTUATOR_NAME, "gripper actuator"
    )
    gripper_ctrl_range = (
        float(model.actuator_ctrlrange[gripper_actuator_id, 0]),
        float(model.actuator_ctrlrange[gripper_actuator_id, 1]),
    )

    home_key_id = _require_id(model, mujoco.mjtObj.mjOBJ_KEY, keyframe_name, "keyframe")
    key_qpos = model.key_qpos[home_key_id]
    key_ctrl = model.key_ctrl[home_key_id]

    home_arm_qpos = tuple(float(key_qpos[idx]) for idx in arm_qpos_indices)
    home_finger_qpos = tuple(float(key_qpos[idx]) for idx in finger_qpos_indices)
    robot_ctrl_ids = (*arm_actuator_ids, gripper_actuator_id)
    home_ctrl = tuple(float(key_ctrl[aid]) for aid in robot_ctrl_ids)

    return RobotMetadata(
        arm_joint_names=ARM_JOINT_NAMES,
        arm_joint_ids=arm_joint_ids,
        arm_qpos_indices=arm_qpos_indices,
        arm_joint_limits=arm_joint_limits,
        finger_joint_names=FINGER_JOINT_NAMES,
        finger_joint_ids=finger_joint_ids,
        finger_qpos_indices=finger_qpos_indices,
        finger_joint_limits=finger_joint_limits,
        arm_actuator_names=ARM_ACTUATOR_NAMES,
        arm_actuator_ids=arm_actuator_ids,
        arm_ctrl_ranges=arm_ctrl_ranges,
        gripper_actuator_name=GRIPPER_ACTUATOR_NAME,
        gripper_actuator_id=gripper_actuator_id,
        gripper_ctrl_range=gripper_ctrl_range,
        home_keyframe_id=home_key_id,
        home_arm_qpos=home_arm_qpos,
        home_finger_qpos=home_finger_qpos,
        home_ctrl=home_ctrl,
    )


def validate_numerical_state(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    """Verify simulation arrays contain only finite values."""
    if not np.isfinite(data.qpos).all():
        raise ModelLoadError("Non-finite values detected in data.qpos")
    if not np.isfinite(data.qvel).all():
        raise ModelLoadError("Non-finite values detected in data.qvel")
    if model.nu > 0 and not np.isfinite(data.ctrl).all():
        raise ModelLoadError("Non-finite values detected in data.ctrl")
    if not np.isfinite(data.xpos).all():
        raise ModelLoadError("Non-finite values detected in data.xpos")


def initialize_robot_at_home(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    keyframe_name: str = "home",
    warmup_steps: int = 5,
) -> int:
    """Reset simulation to the official Panda home keyframe and settle physics."""
    home_key_id = _require_id(model, mujoco.mjtObj.mjOBJ_KEY, keyframe_name, "keyframe")
    mujoco.mj_resetDataKeyframe(model, data, home_key_id)

    if model.nu > 0:
        data.ctrl[:] = model.key_ctrl[home_key_id]

    mujoco.mj_forward(model, data)
    validate_numerical_state(model, data)

    for _ in range(max(0, warmup_steps)):
        mujoco.mj_step(model, data)

    validate_numerical_state(model, data)
    return home_key_id


def load_mjcf_model(
    scene_path: Path | str | None = None,
    config: RoboMindConfig | None = None,
) -> tuple[mujoco.MjModel, mujoco.MjData, Path]:
    """Load a MuJoCo MJCF model from disk and allocate MjData."""
    resolved_path = resolve_scene_path(scene_path=scene_path, config=config)
    logger.info("Loading MJCF scene from %s", resolved_path)

    try:
        model = mujoco.MjModel.from_xml_path(str(resolved_path))
    except Exception as exc:
        raise ModelLoadError(f"Failed to load MJCF model {resolved_path}: {exc}") from exc

    data = mujoco.MjData(model)
    return model, data, resolved_path


def load_simulation(
    scene_path: Path | str | None = None,
    config: RoboMindConfig | None = None,
    keyframe_name: str = "home",
    warmup_steps: int = 5,
) -> LoadedSimulation:
    """Load the RoboMind MuJoCo scene, inspect robot metadata, and reset to home."""
    active_cfg = config or load_stage1_config()
    verify_panda_assets(active_cfg.paths.robots_dir / "franka_emika_panda")

    model, data, resolved_path = load_mjcf_model(scene_path=scene_path, config=active_cfg)
    robot_meta = inspect_robot_metadata(model, keyframe_name=keyframe_name)
    initialize_robot_at_home(
        model,
        data,
        keyframe_name=keyframe_name,
        warmup_steps=warmup_steps,
    )

    logger.info(
        "Initialized simulation %s (nq=%d, nv=%d, nu=%d, home_key_id=%d)",
        resolved_path.name,
        model.nq,
        model.nv,
        model.nu,
        robot_meta.home_keyframe_id,
    )
    return LoadedSimulation(model=model, data=data, scene_path=resolved_path, robot=robot_meta)
