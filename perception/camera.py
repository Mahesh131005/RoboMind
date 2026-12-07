"""MuJoCo RGB-D camera capture and calibration utilities for RoboMind AI."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import mujoco
import numpy as np

logger = logging.getLogger("robomind.perception.camera")


class CameraCaptureError(RuntimeError):
    """Raised when MuJoCo camera initialization or frame capture fails."""


@dataclass(frozen=True)
class CameraParameters:
    """Intrinsic and extrinsic parameters for a MuJoCo pinhole camera.

    MuJoCo camera coordinate convention:
        - +X: right in image plane
        - +Y: up in image plane
        - -Z: forward along camera optical axis (away from camera)
    """

    camera_name: str
    camera_id: int
    width: int
    height: int
    fovy_deg: float
    fx: float
    fy: float
    cx: float
    cy: float
    intrinsic_matrix: np.ndarray
    camera_position_world: np.ndarray
    camera_rotation_world: np.ndarray
    extrinsic_cam_to_world: np.ndarray
    z_near: float
    z_far: float
    depth_convention: str = "metric_camera_z_meters"

    def to_dict(self) -> dict[str, Any]:
        """Serialize camera parameters to a JSON-compatible dictionary."""
        return {
            "camera_name": self.camera_name,
            "camera_id": self.camera_id,
            "width": self.width,
            "height": self.height,
            "fovy_deg": self.fovy_deg,
            "fx": self.fx,
            "fy": self.fy,
            "cx": self.cx,
            "cy": self.cy,
            "intrinsic_matrix": self.intrinsic_matrix.tolist(),
            "camera_position_world": self.camera_position_world.tolist(),
            "camera_rotation_world": self.camera_rotation_world.tolist(),
            "extrinsic_cam_to_world": self.extrinsic_cam_to_world.tolist(),
            "z_near": self.z_near,
            "z_far": self.z_far,
            "depth_convention": self.depth_convention,
        }


@dataclass(frozen=True)
class CameraObservation:
    """Synchronized RGB and metric depth observation from a single camera frame."""

    rgb: np.ndarray
    depth: np.ndarray
    camera_params: CameraParameters
    timestamp: float


def convert_mujoco_depth_to_meters(
    raw_depth: np.ndarray,
    z_near: float,
    z_far: float,
    is_normalized_buffer: bool = False,
) -> np.ndarray:
    """Ensure depth values are metric camera-Z distances in metres (float32).

    In MuJoCo >= 3.0 (including MuJoCo 4.1.0), ``Renderer.enable_depth_rendering()``
    already outputs metric Z-depth in metres along the camera's forward (-Z) axis.
    If ``is_normalized_buffer=True`` (for legacy OpenGL [0, 1] depth buffers), this
    applies the perspective z-buffer linearization using ``z_near`` and ``z_far``.
    """
    arr = np.asarray(raw_depth, dtype=np.float32)
    if arr.ndim != 2:
        raise CameraCaptureError(f"Expected 2D depth image, got shape {arr.shape}")

    if is_normalized_buffer:
        if z_near <= 0.0 or z_far <= z_near:
            raise CameraCaptureError(
                f"Invalid clip planes for depth linearization: z_near={z_near}, z_far={z_far}"
            )
        # Standard OpenGL normalized depth [0, 1] -> metric distance along -Z.
        denom = z_far - arr * (z_far - z_near)
        denom = np.where(np.abs(denom) < 1e-8, 1e-8, denom)
        arr = (z_near * z_far) / denom

    if not np.isfinite(arr).all():
        raise CameraCaptureError("Captured depth frame contains NaN or Inf values")

    return arr


class MuJoCoCamera:
    """Offscreen RGB-D camera wrapper over MuJoCo's ``Renderer`` API."""

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        camera_name: str = "overview",
        width: int = 640,
        height: int = 480,
    ) -> None:
        if width <= 0 or height <= 0:
            raise ValueError(f"Camera dimensions must be positive, got {width}x{height}")

        cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)
        if cam_id < 0:
            raise CameraCaptureError(f"Camera {camera_name!r} not found in MuJoCo model")

        offwidth = int(model.vis.global_.offwidth)
        offheight = int(model.vis.global_.offheight)
        if width > offwidth or height > offheight:
            raise CameraCaptureError(
                f"Requested resolution {width}x{height} exceeds model offscreen buffer "
                f"{offwidth}x{offheight}"
            )

        self.model: mujoco.MjModel = model
        self.data: mujoco.MjData = data
        self.camera_name: str = camera_name
        self.camera_id: int = int(cam_id)
        self.width: int = int(width)
        self.height: int = int(height)
        self._renderer: mujoco.Renderer | None = mujoco.Renderer(
            model, height=self.height, width=self.width
        )
        self._closed: bool = False

    def __enter__(self) -> MuJoCoCamera:
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.close()

    def _ensure_open(self) -> mujoco.Renderer:
        if self._closed or self._renderer is None:
            raise CameraCaptureError("Cannot capture from a closed MuJoCoCamera")
        return self._renderer

    def get_camera_parameters(self) -> CameraParameters:
        """Compute current pinhole intrinsics and world extrinsics for this camera."""
        mujoco.mj_forward(self.model, self.data)

        fovy_deg = float(self.model.cam_fovy[self.camera_id])
        fovy_rad = np.deg2rad(fovy_deg)
        fy = float(0.5 * self.height / np.tan(0.5 * fovy_rad))
        fx = fy  # MuJoCo uses square pixels.
        cx = float(self.width / 2.0)
        cy = float(self.height / 2.0)

        intrinsic = np.array(
            [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )

        cam_pos = self.data.cam_xpos[self.camera_id].copy().astype(np.float64)
        cam_rot = self.data.cam_xmat[self.camera_id].reshape(3, 3).copy().astype(np.float64)
        extrinsic = np.eye(4, dtype=np.float64)
        extrinsic[:3, :3] = cam_rot
        extrinsic[:3, 3] = cam_pos

        extent = float(self.model.stat.extent)
        z_near = float(self.model.vis.map.znear) * extent
        z_far = float(self.model.vis.map.zfar) * extent

        return CameraParameters(
            camera_name=self.camera_name,
            camera_id=self.camera_id,
            width=self.width,
            height=self.height,
            fovy_deg=fovy_deg,
            fx=fx,
            fy=fy,
            cx=cx,
            cy=cy,
            intrinsic_matrix=intrinsic,
            camera_position_world=cam_pos,
            camera_rotation_world=cam_rot,
            extrinsic_cam_to_world=extrinsic,
            z_near=z_near,
            z_far=z_far,
        )

    def capture_rgb(self) -> np.ndarray:
        """Render and return an RGB uint8 image with shape ``(height, width, 3)``."""
        renderer = self._ensure_open()
        try:
            renderer.disable_depth_rendering()
            renderer.update_scene(self.data, camera=self.camera_name)
            rgb = renderer.render()
        except Exception as exc:
            raise CameraCaptureError(f"Failed to render RGB frame: {exc}") from exc

        rgb_arr = np.asarray(rgb, dtype=np.uint8).copy()
        if rgb_arr.shape != (self.height, self.width, 3):
            raise CameraCaptureError(
                f"Unexpected RGB shape {rgb_arr.shape}, expected {(self.height, self.width, 3)}"
            )
        return rgb_arr

    def capture_depth(self) -> np.ndarray:
        """Render and return a metric camera-Z depth array in metres ``(height, width)``."""
        renderer = self._ensure_open()
        params = self.get_camera_parameters()
        try:
            renderer.enable_depth_rendering()
            renderer.update_scene(self.data, camera=self.camera_name)
            raw_depth = renderer.render()
        except Exception as exc:
            raise CameraCaptureError(f"Failed to render depth frame: {exc}") from exc
        finally:
            renderer.disable_depth_rendering()

        depth_m = convert_mujoco_depth_to_meters(
            raw_depth,
            z_near=params.z_near,
            z_far=params.z_far,
            is_normalized_buffer=False,
        )
        if depth_m.shape != (self.height, self.width):
            raise CameraCaptureError(
                f"Unexpected depth shape {depth_m.shape}, expected {(self.height, self.width)}"
            )
        return depth_m

    def capture_observation(self) -> CameraObservation:
        """Capture synchronized RGB, metric depth, and camera calibration parameters."""
        params = self.get_camera_parameters()
        rgb = self.capture_rgb()
        depth = self.capture_depth()
        return CameraObservation(
            rgb=rgb,
            depth=depth,
            camera_params=params,
            timestamp=float(self.data.time),
        )

    def close(self) -> None:
        """Release the underlying MuJoCo Renderer resources."""
        if not self._closed and self._renderer is not None:
            try:
                self._renderer.close()
            finally:
                self._renderer = None
                self._closed = True
