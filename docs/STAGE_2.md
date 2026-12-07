# Stage 2 — Computer Vision and Visual Perception

## Overview

Stage 2 adds a camera-only RGB-D perception pipeline to **RoboMind AI** using MuJoCo's `Renderer` and OpenCV (`opencv-python 5.1.0.95`). Perception modules receive **only** rendered RGB frames, metric depth frames, camera calibration parameters, and static scene constants (tabletop height and object dimensions)—never simulator body coordinates.

## Architecture

```text
MuJoCoCamera (perception/camera.py)
  ├── capture_rgb()   -> (480, 640, 3) uint8
  ├── capture_depth() -> (480, 640) float32 metric camera-Z depth (metres)
  └── CameraParameters (fx, fy, cx, cy, R_cam_to_world, t_cam_to_world)
          │
          ▼
ColorObjectDetector (perception/color_detector.py)
  ├── RGB -> HSV conversion
  ├── Configurable HSV ranges (wrap-around red + blue + green + yellow + purple container)
  ├── Morphological open/close filtering + contour area/aspect filtering
  └── Pixel bounding boxes, moments centroids, binary masks, quality scores
          │
          ▼
3D Localization (perception/localization.py)
  ├── pixel_to_camera_coords -> camera_to_world_coords
  ├── Cube: upper-Z visible surface points -> top-face XY centroid + configured Z center
  └── Container: 10th-90th percentile world XY span + configured mid-height
          │
          ▼
SceneUnderstanding (perception/scene_understanding.py) & Visualization (perception/visualization.py)
  ├── SceneObservation / ObjectDetection (JSON-serializable)
  └── Saved artifacts in artifacts/stage2/
```

## Camera & Depth Convention

- **MuJoCo 4.1.0 Depth Output**: `mujoco.Renderer.enable_depth_rendering()` directly returns **metric Z-depth in metres** along the camera's forward (`-Z`) axis (`convert_mujoco_depth_to_meters` preserves metric values and optionally linearizes legacy `[0, 1]` buffers).
- **Camera Frame (`data.cam_xmat`)**: Columns are `[+X_right, +Y_up, -Z_forward]`.
- **Pixel-to-Camera Projection**:
  - `x_cam = ((u - cx) / fx) * d`
  - `y_cam = -((v - cy) / fy) * d` (negated because image row `v` increases downward)
  - `z_cam = -d`
- **Camera-to-World Transform**: `p_world = p_cam @ R_cam_to_world.T + cam_pos_world`.

## HSV Segmentation Configuration

Stored in `configs/perception_config.json`:

| Class | Hue (`0..180`) | Saturation (`0..255`) | Value (`0..255`) |
| --- | --- | --- | --- |
| `RED` | `[0, 10]` and `[170, 180]` | `[110, 255]` | `[70, 255]` |
| `BLUE` | `[100, 130]` | `[110, 255]` | `[60, 255]` |
| `GREEN` | `[40, 85]` | `[80, 255]` | `[60, 255]` |
| `YELLOW` | `[18, 36]` | `[110, 255]` | `[100, 255]` |
| `CONTAINER` (purple) | `[132, 165]` | `[70, 255]` | `[50, 255]` |

*Note*: `mat_container` in `assets/environments/robomind_scene.xml` was updated visually from gray-blue to purple (`rgba="0.56 0.18 0.72 1"`) with no changes to collision geometry or physics.

## Measured Evaluation Results (`overview` 640x480)

Measured via `scripts/run_perception_demo.py`:

| Object | Pixel Centroid `(u, v)` | Estimated World `(x, y, z)` m | Ground Truth `(x, y, z)` m | XY Error |
| --- | --- | --- | --- | --- |
| `cube_red` | `(286.7, 343.6)` | `(0.435, -0.196, 0.025)` | `(0.440, -0.200, 0.025)` | `0.63 cm` |
| `cube_blue` | `(324.6, 352.8)` | `(0.554, -0.135, 0.025)` | `(0.560, -0.140, 0.025)` | `0.78 cm` |
| `cube_green` | `(340.5, 317.4)` | `(0.434, 0.044, 0.025)` | `(0.440, 0.040, 0.025)` | `0.69 cm` |
| `cube_yellow` | `(364.9, 336.7)` | `(0.574, 0.024, 0.025)` | `(0.580, 0.020, 0.025)` | `0.67 cm` |
| `container` | `(395.8, 296.9)` | `(0.484, 0.273, 0.037)` | `(0.480, 0.280, 0.000)` | `0.81 cm` |

- **Mean cube XY localization error**: `0.69 cm` (target `<= 5.0 cm`).
- **Frame processing time**: ~`39.3 ms` per frame.

## Known Limitations

- HSV segmentation assumes distinct, well-lit object colors and single-instance deduplication per color class.
- From an oblique camera, front-facing container walls occlude part of the back base interior, biasing visible-surface container XY slightly toward the camera (~`0.8 cm`).
- Stacked or heavily occluded cubes are not yet separated by instance-level 3D clustering.
