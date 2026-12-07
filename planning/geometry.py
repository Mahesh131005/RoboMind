"""World/camera/robot coordinate geometry, bounding boxes, and workspace checks."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from configs import PathConfig
from language.schemas import ReferenceFrame, RelativeDirection
from perception.camera import CameraParameters


# Default overview camera rotation columns (+X_right, +Y_up, -Z_forward) matching robomind_scene.xml.
_DEFAULT_OVERVIEW_CAM_ROT = np.array(
    [
        [0.65490770, -0.31523616, 0.68682026],
        [0.75570888, 0.27318799, -0.59520788],
        [0.0, 0.90884239, 0.41713968],
    ],
    dtype=np.float64,
)


@dataclass(frozen=True)
class ContainerGeometryConfig:
    """Authoritative static container dimensions derived from robomind_scene.xml."""

    interior_width_m: float = 0.20
    interior_depth_m: float = 0.20
    interior_floor_z: float = 0.010
    wall_height_m: float = 0.075
    wall_thickness_m: float = 0.012
    wall_clearance_m: float = 0.010
    slot_spacing_m: float = 0.090


@dataclass(frozen=True)
class EnvironmentGeometryConfig:
    """Static tabletop and object dimension configuration."""

    table_top_z: float = 0.0
    table_bounds_x: tuple[float, float] = (-0.25, 1.05)
    table_bounds_y: tuple[float, float] = (-0.65, 0.65)
    usable_workspace_x: tuple[float, float] = (0.24, 0.85)
    usable_workspace_y: tuple[float, float] = (-0.55, 0.55)
    cube_size_m: float = 0.05
    container: ContainerGeometryConfig = field(default_factory=ContainerGeometryConfig)


@dataclass(frozen=True)
class RobotPlanningConfig:
    """Robot base geometry and approach/lift offset parameters."""

    base_position: tuple[float, float, float] = (0.0, 0.0, 0.0)
    min_reach_radius_m: float = 0.22
    max_reach_radius_m: float = 0.85
    max_workspace_z_m: float = 1.10
    orientation_hint: str = "TOP_DOWN"
    approach_offset_z_m: float = 0.12
    lift_offset_z_m: float = 0.15
    retreat_offset_z_m: float = 0.12
    place_clearance_z_m: float = 0.002


@dataclass(frozen=True)
class SpatialPlanningConfig:
    """Clearances and displacement step sizes for spatial reasoning."""

    next_to_clearance_m: float = 0.04
    relative_step_distance_m: float = 0.12
    vertical_step_distance_m: float = 0.08
    candidate_direction_order: tuple[str, ...] = ("RIGHT", "LEFT", "FRONT", "BEHIND")
    min_stack_support_ratio: float = 0.85
    collision_clearance_m: float = 0.005


@dataclass(frozen=True)
class PlanningConfig:
    """Complete Stage 4 planning configuration loaded from ``configs/planning_config.json``."""

    schema_version: str = "1.0.0"
    environment: EnvironmentGeometryConfig = field(default_factory=EnvironmentGeometryConfig)
    robot: RobotPlanningConfig = field(default_factory=RobotPlanningConfig)
    spatial: SpatialPlanningConfig = field(default_factory=SpatialPlanningConfig)

    @classmethod
    def from_json(cls, config_path: Path | str | None = None) -> PlanningConfig:
        target = (
            Path(config_path)
            if config_path is not None
            else PathConfig().configs_dir / "planning_config.json"
        )
        if not target.is_file():
            raise FileNotFoundError(f"Planning config file not found: {target}")

        payload: dict[str, Any] = json.loads(target.read_text(encoding="utf-8"))
        env_d = payload.get("environment", {})
        cont_d = env_d.get("container", {})
        rob_d = payload.get("robot", {})
        spa_d = payload.get("spatial", {})

        cont_cfg = ContainerGeometryConfig(
            interior_width_m=float(cont_d.get("interior_width_m", 0.20)),
            interior_depth_m=float(cont_d.get("interior_depth_m", 0.20)),
            interior_floor_z=float(cont_d.get("interior_floor_z", 0.010)),
            wall_height_m=float(cont_d.get("wall_height_m", 0.075)),
            wall_thickness_m=float(cont_d.get("wall_thickness_m", 0.012)),
            wall_clearance_m=float(cont_d.get("wall_clearance_m", 0.010)),
            slot_spacing_m=float(cont_d.get("slot_spacing_m", 0.090)),
        )
        env_cfg = EnvironmentGeometryConfig(
            table_top_z=float(env_d.get("table_top_z", 0.0)),
            table_bounds_x=tuple(float(v) for v in env_d.get("table_bounds_x", (-0.25, 1.05))),
            table_bounds_y=tuple(float(v) for v in env_d.get("table_bounds_y", (-0.65, 0.65))),
            usable_workspace_x=tuple(
                float(v) for v in env_d.get("usable_workspace_x", (0.24, 0.85))
            ),
            usable_workspace_y=tuple(
                float(v) for v in env_d.get("usable_workspace_y", (-0.55, 0.55))
            ),
            cube_size_m=float(env_d.get("cube_size_m", 0.05)),
            container=cont_cfg,
        )
        rob_cfg = RobotPlanningConfig(
            base_position=tuple(float(v) for v in rob_d.get("base_position", (0.0, 0.0, 0.0))),
            min_reach_radius_m=float(rob_d.get("min_reach_radius_m", 0.22)),
            max_reach_radius_m=float(rob_d.get("max_reach_radius_m", 0.85)),
            max_workspace_z_m=float(rob_d.get("max_workspace_z_m", 1.10)),
            orientation_hint=str(rob_d.get("orientation_hint", "TOP_DOWN")),
            approach_offset_z_m=float(rob_d.get("approach_offset_z_m", 0.12)),
            lift_offset_z_m=float(rob_d.get("lift_offset_z_m", 0.15)),
            retreat_offset_z_m=float(rob_d.get("retreat_offset_z_m", 0.12)),
            place_clearance_z_m=float(rob_d.get("place_clearance_z_m", 0.002)),
        )
        spa_cfg = SpatialPlanningConfig(
            next_to_clearance_m=float(spa_d.get("next_to_clearance_m", 0.04)),
            relative_step_distance_m=float(spa_d.get("relative_step_distance_m", 0.12)),
            vertical_step_distance_m=float(spa_d.get("vertical_step_distance_m", 0.08)),
            candidate_direction_order=tuple(
                str(d) for d in spa_d.get("candidate_direction_order", ("RIGHT", "LEFT", "FRONT", "BEHIND"))
            ),
            min_stack_support_ratio=float(spa_d.get("min_stack_support_ratio", 0.85)),
            collision_clearance_m=float(spa_d.get("collision_clearance_m", 0.005)),
        )
        return cls(
            schema_version=str(payload.get("schema_version", "1.0.0")),
            environment=env_cfg,
            robot=rob_cfg,
            spatial=spa_cfg,
        )


def validate_finite_coords(coords: Sequence[float] | np.ndarray, label: str = "coords") -> np.ndarray:
    """Validate that coordinates are 3D and strictly finite."""
    arr = np.asarray(coords, dtype=np.float64)
    if arr.shape != (3,):
        raise ValueError(f"{label} must have shape (3,), got {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError(f"{label} contains NaN or Inf values: {arr!r}")
    return arr


def euclidean_distance_3d(
    a: Sequence[float] | np.ndarray,
    b: Sequence[float] | np.ndarray,
) -> float:
    """Compute 3D Euclidean distance between two finite 3D points."""
    pa = validate_finite_coords(a, "point_a")
    pb = validate_finite_coords(b, "point_b")
    return float(np.linalg.norm(pa - pb))


def planar_distance_2d(
    a: Sequence[float] | np.ndarray,
    b: Sequence[float] | np.ndarray,
) -> float:
    """Compute horizontal (X, Y) planar Euclidean distance between two coordinates."""
    pa = np.asarray(a, dtype=np.float64)
    pb = np.asarray(b, dtype=np.float64)
    if pa.shape[0] < 2 or pb.shape[0] < 2:
        raise ValueError("Points must have at least 2 dimensions for planar distance")
    if not (np.isfinite(pa[:2]).all() and np.isfinite(pb[:2]).all()):
        raise ValueError("Planar coordinates contain NaN or Inf")
    return float(math.hypot(float(pa[0] - pb[0]), float(pa[1] - pb[1])))


def normalize_vector(vec: Sequence[float] | np.ndarray) -> np.ndarray:
    """Normalize a finite vector to unit length, rejecting zero-length vectors."""
    arr = np.asarray(vec, dtype=np.float64)
    if not np.isfinite(arr).all():
        raise ValueError(f"Vector contains non-finite entries: {arr!r}")
    norm = float(np.linalg.norm(arr))
    if norm < 1e-9:
        raise ValueError("Cannot normalize a zero-length vector")
    return arr / norm


@dataclass(frozen=True)
class BoundingBox2D:
    """Axis-aligned 2D footprint on the tabletop XY plane."""

    min_x: float
    max_x: float
    min_y: float
    max_y: float

    @classmethod
    def from_center(cls, cx: float, cy: float, half_x: float, half_y: float) -> BoundingBox2D:
        return cls(
            min_x=float(cx - half_x),
            max_x=float(cx + half_x),
            min_y=float(cy - half_y),
            max_y=float(cy + half_y),
        )

    def contains_point(self, x: float, y: float) -> bool:
        return (self.min_x <= x <= self.max_x) and (self.min_y <= y <= self.max_y)

    def contains_box(self, inner: BoundingBox2D, margin: float = 0.0) -> bool:
        return (
            inner.min_x >= self.min_x + margin
            and inner.max_x <= self.max_x - margin
            and inner.min_y >= self.min_y + margin
            and inner.max_y <= self.max_y - margin
        )

    def overlaps(self, other: BoundingBox2D, clearance: float = 0.0) -> bool:
        return not (
            self.max_x + clearance <= other.min_x
            or other.max_x + clearance <= self.min_x
            or self.max_y + clearance <= other.min_y
            or other.max_y + clearance <= self.min_y
        )


@dataclass(frozen=True)
class FrameAxes:
    """Horizontal tabletop basis vectors (right, forward, up) in world coordinates."""

    right_xy: np.ndarray
    forward_xy: np.ndarray
    up_z: np.ndarray


def world_frame_axes() -> FrameAxes:
    """Return the global WORLD frame axes (+X forward, +Y left, -Y right, +Z up)."""
    return FrameAxes(
        right_xy=np.array([0.0, -1.0, 0.0], dtype=np.float64),
        forward_xy=np.array([1.0, 0.0, 0.0], dtype=np.float64),
        up_z=np.array([0.0, 0.0, 1.0], dtype=np.float64),
    )


def frame_axes_from_camera(camera_params: CameraParameters | None = None) -> FrameAxes:
    """Compute horizontal right/forward axes from MuJoCo camera extrinsics.

    MuJoCo camera columns are [+X_right, +Y_up, -Z_forward]. We project +X_right
    and -Z_forward onto the horizontal tabletop plane (Z=0) and normalize.
    """
    rot = (
        camera_params.camera_rotation_world
        if camera_params is not None
        else _DEFAULT_OVERVIEW_CAM_ROT
    )
    cam_right_3d = rot[:, 0]
    cam_forward_3d = -rot[:, 2]

    right_proj = np.array([cam_right_3d[0], cam_right_3d[1], 0.0], dtype=np.float64)
    fwd_proj = np.array([cam_forward_3d[0], cam_forward_3d[1], 0.0], dtype=np.float64)

    return FrameAxes(
        right_xy=normalize_vector(right_proj),
        forward_xy=normalize_vector(fwd_proj),
        up_z=np.array([0.0, 0.0, 1.0], dtype=np.float64),
    )


def frame_axes_from_robot_base(robot_rotation_world: np.ndarray | None = None) -> FrameAxes:
    """Compute horizontal right/forward axes from the robot base rotation matrix."""
    rot = np.eye(3, dtype=np.float64) if robot_rotation_world is None else np.asarray(robot_rotation_world, dtype=np.float64)
    if rot.shape != (3, 3) or not np.isfinite(rot).all():
        raise ValueError("robot_rotation_world must be a finite 3x3 matrix")

    # Standard robotics base frame: +X forward, +Y left (-Y right).
    fwd_3d = rot @ np.array([1.0, 0.0, 0.0], dtype=np.float64)
    right_3d = rot @ np.array([0.0, -1.0, 0.0], dtype=np.float64)

    return FrameAxes(
        right_xy=normalize_vector(np.array([right_3d[0], right_3d[1], 0.0], dtype=np.float64)),
        forward_xy=normalize_vector(np.array([fwd_3d[0], fwd_3d[1], 0.0], dtype=np.float64)),
        up_z=np.array([0.0, 0.0, 1.0], dtype=np.float64),
    )


def get_frame_axes(
    reference_frame: ReferenceFrame,
    camera_params: CameraParameters | None = None,
    robot_rotation_world: np.ndarray | None = None,
) -> FrameAxes:
    """Resolve horizontal basis vectors for any supported ReferenceFrame."""
    if reference_frame == ReferenceFrame.OVERVIEW_CAMERA:
        return frame_axes_from_camera(camera_params)
    if reference_frame == ReferenceFrame.ROBOT_BASE:
        return frame_axes_from_robot_base(robot_rotation_world)
    if reference_frame == ReferenceFrame.WORLD:
        return world_frame_axes()
    raise ValueError(f"Unsupported ReferenceFrame: {reference_frame!r}")


def direction_to_world_vector(
    direction: RelativeDirection,
    reference_frame: ReferenceFrame,
    camera_params: CameraParameters | None = None,
    robot_rotation_world: np.ndarray | None = None,
) -> np.ndarray:
    """Convert a RelativeDirection in ``reference_frame`` into a unit world 3D vector."""
    axes = get_frame_axes(
        reference_frame=reference_frame,
        camera_params=camera_params,
        robot_rotation_world=robot_rotation_world,
    )
    mapping: dict[RelativeDirection, np.ndarray] = {
        RelativeDirection.RIGHT: axes.right_xy,
        RelativeDirection.LEFT: -axes.right_xy,
        RelativeDirection.FRONT: axes.forward_xy,
        RelativeDirection.BEHIND: -axes.forward_xy,
        RelativeDirection.UP: axes.up_z,
        RelativeDirection.DOWN: -axes.up_z,
    }
    return mapping[direction].copy()


def is_within_tabletop_workspace(
    x: float,
    y: float,
    half_extent: float,
    env_cfg: EnvironmentGeometryConfig,
) -> bool:
    """Check whether an object footprint centered at ``(x, y)`` lies within usable tabletop bounds."""
    workspace = BoundingBox2D(
        min_x=env_cfg.usable_workspace_x[0],
        max_x=env_cfg.usable_workspace_x[1],
        min_y=env_cfg.usable_workspace_y[0],
        max_y=env_cfg.usable_workspace_y[1],
    )
    obj_box = BoundingBox2D.from_center(x, y, half_extent, half_extent)
    return workspace.contains_box(obj_box)


def is_within_robot_reach_approx(
    x: float,
    y: float,
    z: float,
    robot_cfg: RobotPlanningConfig,
) -> bool:
    """Conservative geometric workspace reachability approximation (not IK verification)."""
    bx, by, bz = robot_cfg.base_position
    radial_xy = math.hypot(x - bx, y - by)
    if radial_xy < robot_cfg.min_reach_radius_m or radial_xy > robot_cfg.max_reach_radius_m:
        return False
    if z < -0.05 or z > (bz + robot_cfg.max_workspace_z_m):
        return False
    return True
