"""Calibrated top-down grasp geometry and pose planning for the Franka Panda gripper."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from configs import PathConfig


@dataclass(frozen=True)
class GraspConfig:
    """Calibrated offsets between Franka hand origin, fingertip pads, and cube geometry."""

    hand_to_fingertip_center_z_m: float = 0.103
    hand_to_fingertip_bottom_z_m: float = 0.1114
    pre_grasp_clearance_z_m: float = 0.130
    lift_height_z_m: float = 0.180
    transit_clearance_z_m: float = 0.200
    place_release_clearance_z_m: float = 0.011
    retreat_clearance_z_m: float = 0.150
    table_top_z: float = 0.0
    cube_size_m: float = 0.050
    min_finger_table_clearance_m: float = 0.010
    place_release_open_margin_m: float = 0.006
    finger_outer_housing_m: float = 0.0267
    finger_perp_half_width_m: float = 0.0105
    hand_to_housing_bottom_z_m: float = 0.0709

    @classmethod
    def from_json(cls, config_path: Path | str | None = None) -> GraspConfig:
        target = (
            Path(config_path)
            if config_path is not None
            else PathConfig().configs_dir / "robotics_config.json"
        )
        if not target.is_file():
            return cls()
        payload: dict[str, Any] = json.loads(target.read_text(encoding="utf-8"))
        g = payload.get("grasp", {})
        return cls(
            hand_to_fingertip_center_z_m=float(g.get("hand_to_fingertip_center_z_m", 0.103)),
            hand_to_fingertip_bottom_z_m=float(g.get("hand_to_fingertip_bottom_z_m", 0.1114)),
            pre_grasp_clearance_z_m=float(g.get("pre_grasp_clearance_z_m", 0.130)),
            lift_height_z_m=float(g.get("lift_height_z_m", 0.180)),
            transit_clearance_z_m=float(g.get("transit_clearance_z_m", 0.200)),
            place_release_clearance_z_m=float(g.get("place_release_clearance_z_m", 0.011)),
            retreat_clearance_z_m=float(g.get("retreat_clearance_z_m", 0.150)),
            table_top_z=float(g.get("table_top_z", 0.0)),
            cube_size_m=float(g.get("cube_size_m", 0.050)),
            min_finger_table_clearance_m=float(g.get("min_finger_table_clearance_m", 0.010)),
            place_release_open_margin_m=float(g.get("place_release_open_margin_m", 0.006)),
            finger_outer_housing_m=float(g.get("finger_outer_housing_m", 0.0267)),
            finger_perp_half_width_m=float(g.get("finger_perp_half_width_m", 0.0105)),
            hand_to_housing_bottom_z_m=float(g.get("hand_to_housing_bottom_z_m", 0.0709)),
        )


@dataclass(frozen=True)
class ContainerReleaseEnvelope:
    """Analytical finger-housing collision envelope inside container interior bounds."""

    slot_xy: tuple[float, float]
    container_center_xy: tuple[float, float]
    yaw_rad: float
    release_width_m: float
    release_hand_z_m: float
    opening_half_span_m: float
    perp_half_span_m: float
    world_x_extent_m: tuple[float, float]
    world_y_extent_m: tuple[float, float]
    min_wall_clearance_m: float
    housing_wall_top_clearance_m: float
    within_container_bounds: bool


@dataclass(frozen=True)
class GraspPlan:
    """Calibrated hand-frame 3D waypoints for top-down pick execution."""

    object_id: str
    object_center_world: tuple[float, float, float]
    pre_grasp_hand_pos: np.ndarray  # (3,)
    grasp_hand_pos: np.ndarray  # (3,)
    lift_hand_pos: np.ndarray  # (3,)
    orientation_matrix: np.ndarray  # (3, 3)
    grasp_offset_z_m: float
    predicted_fingertip_bottom_z_m: float


class GraspPlanningError(ValueError):
    """Raised when a grasp target is invalid or violates table clearance."""


class GraspPlanner:
    """Computes calibrated hand-body targets from perceived cube center coordinates."""

    def __init__(self, config: GraspConfig | None = None) -> None:
        self.config = config or GraspConfig.from_json()

    def plan_top_down_grasp(
        self,
        object_id: str,
        object_position_world: Sequence[float] | np.ndarray,
        top_down_orientation: np.ndarray,
    ) -> GraspPlan:
        """Compute pre-grasp, grasp, and lift hand positions for a cube center."""
        obj_pos = np.asarray(object_position_world, dtype=np.float64)
        if obj_pos.shape != (3,) or not np.isfinite(obj_pos).all():
            raise GraspPlanningError(f"Invalid object position for grasp: {object_position_world!r}")

        rot = np.asarray(top_down_orientation, dtype=np.float64)
        if rot.shape != (3, 3) or not np.isfinite(rot).all():
            raise GraspPlanningError("top_down_orientation must be a finite 3x3 matrix")

        ox, oy, oz = float(obj_pos[0]), float(obj_pos[1]), float(obj_pos[2])
        min_obj_z = self.config.table_top_z + 0.5 * self.config.cube_size_m - 0.010
        if oz < min_obj_z or oz > 0.80:
            raise GraspPlanningError(
                f"Object height z={oz:.4f} m outside valid graspable range [{min_obj_z:.4f}, 0.80] m."
            )

        grasp_hand_z = oz + self.config.hand_to_fingertip_center_z_m
        fingertip_bottom_z = grasp_hand_z - self.config.hand_to_fingertip_bottom_z_m
        if fingertip_bottom_z < self.config.table_top_z + self.config.min_finger_table_clearance_m:
            raise GraspPlanningError(
                f"Fingertip bottom z={fingertip_bottom_z:.4f} m violates minimum tabletop clearance "
                f"{self.config.min_finger_table_clearance_m:.4f} m."
            )

        pre_grasp_hand_z = grasp_hand_z + self.config.pre_grasp_clearance_z_m
        lift_hand_z = grasp_hand_z + self.config.lift_height_z_m

        return GraspPlan(
            object_id=object_id,
            object_center_world=(ox, oy, oz),
            pre_grasp_hand_pos=np.array([ox, oy, pre_grasp_hand_z], dtype=np.float64),
            grasp_hand_pos=np.array([ox, oy, grasp_hand_z], dtype=np.float64),
            lift_hand_pos=np.array([ox, oy, lift_hand_z], dtype=np.float64),
            orientation_matrix=rot.copy(),
            grasp_offset_z_m=self.config.hand_to_fingertip_center_z_m,
            predicted_fingertip_bottom_z_m=fingertip_bottom_z,
        )

    def compute_place_hand_poses(
        self,
        target_center_world: Sequence[float] | np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute ``(transit_hand_pos, release_hand_pos, retreat_hand_pos)`` for placement."""
        tgt = np.asarray(target_center_world, dtype=np.float64)
        if tgt.shape != (3,) or not np.isfinite(tgt).all():
            raise GraspPlanningError(f"Invalid placement target position: {target_center_world!r}")

        tx, ty, tz = float(tgt[0]), float(tgt[1]), float(tgt[2])
        if not math.isfinite(tz) or tz < self.config.table_top_z + 0.5 * self.config.cube_size_m - 0.005:
            raise GraspPlanningError(f"Invalid placement target height z={tz:.4f} m.")

        release_z = tz + self.config.hand_to_fingertip_center_z_m + self.config.place_release_clearance_z_m
        transit_z = tz + self.config.hand_to_fingertip_center_z_m + self.config.transit_clearance_z_m
        retreat_z = tz + self.config.hand_to_fingertip_center_z_m + self.config.retreat_clearance_z_m

        return (
            np.array([tx, ty, transit_z], dtype=np.float64),
            np.array([tx, ty, release_z], dtype=np.float64),
            np.array([tx, ty, retreat_z], dtype=np.float64),
        )

    @staticmethod
    def rotation_with_yaw(base_top_down_rot: np.ndarray, yaw_rad: float) -> np.ndarray:
        """Rotate a top-down end-effector orientation around world +Z by ``yaw_rad``."""
        rot = np.asarray(base_top_down_rot, dtype=np.float64)
        if rot.shape != (3, 3) or not np.isfinite(rot).all():
            raise GraspPlanningError("base_top_down_rot must be a finite 3x3 matrix")
        if not math.isfinite(yaw_rad):
            raise GraspPlanningError(f"yaw_rad must be finite, got {yaw_rad!r}")
        if abs(yaw_rad) < 1e-9:
            return rot.copy()
        c = math.cos(yaw_rad)
        s = math.sin(yaw_rad)
        rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        return rz @ rot

    @staticmethod
    def compute_container_placement_yaw(
        slot_xy: Sequence[float],
        container_center_xy: Sequence[float],
    ) -> float:
        """Choose radial top-down wrist yaw so finger housings point along container diagonals.

        For a 2x2 grid slot ``(dx, dy)`` relative to perceived container center:
        - Quadrant ``(+, +)`` or ``(-, -)`` -> ``+pi/4`` (+45 deg)
        - Quadrant ``(-, +)`` or ``(+, -)`` -> ``-pi/4`` (-45 deg)
        - Single centerline slot offset along X -> ``pi/2`` (fingers open along Y)
        - Center or Y-axis slot -> ``0.0``
        """
        dx = float(slot_xy[0]) - float(container_center_xy[0])
        dy = float(slot_xy[1]) - float(container_center_xy[1])
        if abs(dx) > 1e-4 and abs(dy) > 1e-4:
            return 0.25 * math.pi if (dx * dy) >= 0.0 else -0.25 * math.pi
        if abs(dx) > 1e-4:
            return 0.5 * math.pi
        return 0.0

    def evaluate_container_release_envelope(
        self,
        target_center_world: Sequence[float] | np.ndarray,
        container_center_xy: Sequence[float],
        yaw_rad: float,
        release_width_m: float,
        interior_width_m: float = 0.20,
        interior_depth_m: float = 0.20,
        wall_height_m: float = 0.075,
    ) -> ContainerReleaseEnvelope:
        """Compute finger-housing XY bounds and container wall clearance at release height."""
        tx, ty, tz = float(target_center_world[0]), float(target_center_world[1]), float(target_center_world[2])
        cx, cy = float(container_center_xy[0]), float(container_center_xy[1])
        release_z = tz + self.config.hand_to_fingertip_center_z_m + self.config.place_release_clearance_z_m

        opening_half = 0.5 * float(release_width_m) + self.config.finger_outer_housing_m
        perp_half = self.config.finger_perp_half_width_m
        c = abs(math.cos(yaw_rad))
        s = abs(math.sin(yaw_rad))
        half_x = opening_half * c + perp_half * s
        half_y = opening_half * s + perp_half * c

        x_min, x_max = tx - half_x, tx + half_x
        y_min, y_max = ty - half_y, ty + half_y
        wall_x_min, wall_x_max = cx - 0.5 * interior_width_m, cx + 0.5 * interior_width_m
        wall_y_min, wall_y_max = cy - 0.5 * interior_depth_m, cy + 0.5 * interior_depth_m

        min_wall_clearance = min(
            x_min - wall_x_min,
            wall_x_max - x_max,
            y_min - wall_y_min,
            wall_y_max - y_max,
        )
        housing_wall_top_clearance = (release_z - self.config.hand_to_housing_bottom_z_m) - wall_height_m
        return ContainerReleaseEnvelope(
            slot_xy=(tx, ty),
            container_center_xy=(cx, cy),
            yaw_rad=float(yaw_rad),
            release_width_m=float(release_width_m),
            release_hand_z_m=float(release_z),
            opening_half_span_m=float(opening_half),
            perp_half_span_m=float(perp_half),
            world_x_extent_m=(float(x_min), float(x_max)),
            world_y_extent_m=(float(y_min), float(y_max)),
            min_wall_clearance_m=float(min_wall_clearance),
            housing_wall_top_clearance_m=float(housing_wall_top_clearance),
            within_container_bounds=(min_wall_clearance > 0.0 and housing_wall_top_clearance > 0.0),
        )
