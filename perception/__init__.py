"""Visual perception package for RoboMind AI."""

from perception.camera import (
    CameraCaptureError,
    CameraObservation,
    CameraParameters,
    MuJoCoCamera,
    convert_mujoco_depth_to_meters,
)
from perception.color_detector import (
    REQUIRED_DETECTION_CLASSES,
    ColorDetection,
    ColorDetectorConfig,
    ColorObjectDetector,
    DetectionError,
)
from perception.localization import (
    LocalizationConfig,
    LocalizationError,
    camera_to_world_coords,
    estimate_container_world_position,
    estimate_cube_world_position,
    extract_valid_mask_world_points,
    pixel_to_camera_coords,
    pixel_to_world_coords,
)
from perception.scene_understanding import (
    ObjectDetection,
    SceneObservation,
    SceneUnderstanding,
    load_perception_settings,
)
from perception.visualization import (
    annotate_scene,
    render_depth_colormap,
    save_stage2_artifacts,
)

__all__ = [
    "CameraCaptureError",
    "CameraObservation",
    "CameraParameters",
    "ColorDetection",
    "ColorDetectorConfig",
    "ColorObjectDetector",
    "DetectionError",
    "LocalizationConfig",
    "LocalizationError",
    "MuJoCoCamera",
    "ObjectDetection",
    "REQUIRED_DETECTION_CLASSES",
    "SceneObservation",
    "SceneUnderstanding",
    "annotate_scene",
    "camera_to_world_coords",
    "convert_mujoco_depth_to_meters",
    "estimate_container_world_position",
    "estimate_cube_world_position",
    "extract_valid_mask_world_points",
    "load_perception_settings",
    "pixel_to_camera_coords",
    "pixel_to_world_coords",
    "render_depth_colormap",
    "save_stage2_artifacts",
]
