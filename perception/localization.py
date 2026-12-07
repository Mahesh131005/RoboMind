"""Depth-based pixel-to-world 3D localization for RoboMind AI."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

from perception.camera import CameraParameters

logger = logging.getLogger("robomind.perception.localization")


class LocalizationError(ValueError):
    """Raised when 3D localization receives invalid depth or mask inputs."""


@dataclass(frozen=True)
class LocalizationConfig:
    """Static scene geometry and depth filtering parameters used for 3D localization."""

    table_top_z: float = 0.0
    cube_size_m: float = 0.05
    container_height_m: float = 0.075
    min_valid_depth_m: float = 0.05
    max_valid_depth_m: float = 15.0
    top_surface_percentile: float = 75.0
    min_valid_pixels: int = 8


def pixel_to_camera_coords(
    u: float | np.ndarray,
    v: float | np.ndarray,
    depth_m: float | np.ndarray,
    camera_params: CameraParameters,
) -> np.ndarray:
    """Convert pixel coordinate(s) ``(u, v)`` and metric depth to MuJoCo camera coordinates.

    Image convention:
        - ``u`` increases left -> right (columns, 0..width-1)
        - ``v`` increases top -> bottom (rows, 0..height-1)
    MuJoCo camera convention:
        - ``+X`` right, ``+Y`` up, ``-Z`` forward
    """
    u_arr = np.asarray(u, dtype=np.float64)
    v_arr = np.asarray(v, dtype=np.float64)
    d_arr = np.asarray(depth_m, dtype=np.float64)

    if np.any(~np.isfinite(d_arr)) or np.any(d_arr <= 0.0):
        raise LocalizationError("Depth values must be finite and strictly positive")

    x_cam = ((u_arr - camera_params.cx) / camera_params.fx) * d_arr
    y_cam = -((v_arr - camera_params.cy) / camera_params.fy) * d_arr
    z_cam = -d_arr
    return np.stack([x_cam, y_cam, z_cam], axis=-1)


def camera_to_world_coords(
    points_cam: np.ndarray,
    camera_params: CameraParameters,
) -> np.ndarray:
    """Transform point(s) from MuJoCo camera frame to world coordinates."""
    pts = np.asarray(points_cam, dtype=np.float64)
    if pts.shape[-1] != 3:
        raise LocalizationError(f"Expected (..., 3) camera points, got shape {pts.shape}")
    return pts @ camera_params.camera_rotation_world.T + camera_params.camera_position_world


def pixel_to_world_coords(
    u: float | np.ndarray,
    v: float | np.ndarray,
    depth_m: float | np.ndarray,
    camera_params: CameraParameters,
) -> np.ndarray:
    """Project pixel coordinate(s) and metric depth directly into 3D world coordinates."""
    pts_cam = pixel_to_camera_coords(u, v, depth_m, camera_params)
    return camera_to_world_coords(pts_cam, camera_params)


def extract_valid_mask_world_points(
    mask: np.ndarray,
    depth_image: np.ndarray,
    camera_params: CameraParameters,
    loc_cfg: LocalizationConfig,
) -> np.ndarray:
    """Extract and unproject all valid depth pixels inside a binary object mask."""
    if mask.shape != depth_image.shape:
        raise LocalizationError(
            f"Mask shape {mask.shape} does not match depth shape {depth_image.shape}"
        )

    ys, xs = np.nonzero(mask > 0)
    if len(xs) == 0:
        raise LocalizationError("Object mask contains no foreground pixels")

    depths = depth_image[ys, xs].astype(np.float64)
    valid = (
        np.isfinite(depths)
        & (depths >= loc_cfg.min_valid_depth_m)
        & (depths <= loc_cfg.max_valid_depth_m)
    )
    if int(np.sum(valid)) < loc_cfg.min_valid_pixels:
        raise LocalizationError(
            f"Insufficient valid depth pixels in mask: {int(np.sum(valid))} < {loc_cfg.min_valid_pixels}"
        )

    return pixel_to_world_coords(
        xs[valid].astype(np.float64),
        ys[valid].astype(np.float64),
        depths[valid],
        camera_params,
    )


def estimate_cube_world_position(
    mask: np.ndarray,
    depth_image: np.ndarray,
    camera_params: CameraParameters,
    loc_cfg: LocalizationConfig,
) -> np.ndarray:
    """Estimate a cube's 3D world center from its visible top surface and configured size.

    Selects the upper-Z surface points within the segmentation mask to approximate
    the cube's top face centroid in world (X, Y), and computes the center height Z
    using the configured table height and cube edge length when resting on the table.
    """
    pts_world = extract_valid_mask_world_points(mask, depth_image, camera_params, loc_cfg)

    # Filter upper surface points (top face of the cube) to reduce side-face oblique bias.
    z_vals = pts_world[:, 2]
    z_thresh = float(np.percentile(z_vals, loc_cfg.top_surface_percentile))
    top_pts = pts_world[z_vals >= z_thresh]
    if len(top_pts) < 3:
        top_pts = pts_world

    x_est = float(np.median(top_pts[:, 0]))
    y_est = float(np.median(top_pts[:, 1]))

    top_z_est = float(np.median(top_pts[:, 2]))
    expected_table_top_z = loc_cfg.table_top_z + loc_cfg.cube_size_m
    if abs(top_z_est - expected_table_top_z) <= 0.025:
        z_est = loc_cfg.table_top_z + 0.5 * loc_cfg.cube_size_m
    else:
        z_est = top_z_est - 0.5 * loc_cfg.cube_size_m

    return np.array([x_est, y_est, z_est], dtype=np.float64)


def estimate_container_world_position(
    mask: np.ndarray,
    depth_image: np.ndarray,
    camera_params: CameraParameters,
    loc_cfg: LocalizationConfig,
) -> np.ndarray:
    """Estimate the container's approximate 3D world position from visible mask points.

    Note: From an oblique elevated camera, nearer container walls occupy more pixels
    than the occluded interior back base, which introduces a few centimetres of bias
    toward the camera.
    """
    pts_world = extract_valid_mask_world_points(mask, depth_image, camera_params, loc_cfg)
    x_est = float(0.5 * (np.percentile(pts_world[:, 0], 10.0) + np.percentile(pts_world[:, 0], 90.0)))
    y_est = float(0.5 * (np.percentile(pts_world[:, 1], 10.0) + np.percentile(pts_world[:, 1], 90.0)))
    z_est = loc_cfg.table_top_z + 0.5 * loc_cfg.container_height_m
    return np.array([x_est, y_est, z_est], dtype=np.float64)
