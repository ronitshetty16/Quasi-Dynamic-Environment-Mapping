# Mapping Quasi-Dynamic Environments

## Overview

This repository implements a full pipeline for 3D reconstruction and semantic mapping of articulated environments, with a focus on tool cabinets containing multiple drawers. The system blends:

- Structure-from-Motion (SfM) and dense reconstruction with COLMAP
- learned image matching using SuperPoint + SuperGlue
- point cloud alignment, registration, and drawer extraction with Open3D
- articulation modeling of prismatic drawers
- object detection and semantic 3D object localization
- interactive visualization of drawer states, open/close motion, and object placement

The end result is a 3D scene graph representing the base cabinet, tracked drawer motion, and detected object positions relative to drawer geometry.

---

## Key Features

- Automated COLMAP dense reconstruction for multiple cabinet states
- SuperGlue-based feature matching to improve sparse reconstruction robustness
- Multi-cloud alignment of base and drawer scans into a shared coordinate frame
- Drawer extraction by subtracting base cabinet geometry from scanned drawer states
- Articulation estimation with prismatic joint parameters and open/closed centroids
- Scene graph generation to support semantic queries and visual simulation
- Support for object detection training and object-to-drawer mapping
- Video frame extraction and SAM-based mask tracking of drawer objects

---

## Architecture

The repository is organized into three main areas:

### 1. Dynamic Scene Reconstruction (`dynamic_scene/`)

- `colmap_mvs.py`
  - Runs a standard COLMAP reconstruction pipeline from image folders
  - Produces sparse and dense reconstructions plus fused point clouds

- `colmap_mvs_with_superglue.py`
  - Builds COLMAP databases with SuperPoint and SuperGlue
  - Improves matching across difficult images and avoids common COLMAP failure modes

- `align_maps.py`
  - Aligns multiple reconstructed drawer scans to a base cabinet scan
  - Uses Open3D FPFH features and global registration

- `articulation.py`
  - Extracts moving drawer geometry by comparing each drawer cloud to the static base
  - Estimates drawer axes, travel distances, and prismatic motion parameters

- `animate_articulations.py`
  - Builds an articulated cabinet scene graph
  - Offers interactive Open3D visualization of drawer open/close motion
  - Simulates animation through stored articulation parameters

- `visualize_model.py`
  - Utility routines for Open3D visualization and interactive point cloud inspection

- `read_write_model.py`
  - Reads COLMAP binary/text camera, image, and 3D point model files
  - Converts COLMAP reconstruction data into Open3D geometry for visualization

- `detect_objects.py`
  - Integrates GroundingDINO and SAM for grounded object detection and mask extraction
  - Maps detected objects into drawer geometry and records object-to-drawer relationships

### 2. ML and Object Detection (`ml/`)

- `download_dataset.py`
  - Downloads a Roboflow dataset for drawer object detection

- `train_yolo.py`
  - Trains a YOLOv12 model using the local dataset configuration

- `dataset/data.yaml`
  - Defines the train/val/test splits and object classes
  - Includes 10 drawer-related categories such as `battery`, `pen`, `stapler`, and `tweezer`

### 3. Video and Frame Processing (`src/`)

- `extract_frames.py`
  - Extracts video frames at a configurable rate
  - Optional rotation support for upright output frames

- `run_sam_v2.py`
  - Runs SAM v2 segmentation on extracted frames
  - Saves predicted masks for later use

- `track_drawers.py`
  - Performs user-assisted SAM video tracking of drawer objects
  - Supports interactive annotation, prompt propagation, and mask video export

---

## Typical Pipeline

1. Extract frames from a cabinet video:
   ```bash
   python src/extract_frames.py
   ```

2. Run COLMAP dense reconstruction for each dataset state:
   ```bash
   python dynamic_scene/colmap_mvs.py
   ```

3. Optionally use learned matching to build a more robust COLMAP database:
   ```bash
   python dynamic_scene/colmap_mvs_with_superglue.py
   ```

4. Align drawer reconstructions to the base cabinet:
   ```bash
   python dynamic_scene/align_maps.py
   ```

5. Extract drawer motion and build the articulated scene graph:
   ```bash
   python dynamic_scene/animate_articulations.py
   ```

6. Train or evaluate object detection for drawer items:
   ```bash
   python ml/train_yolo.py
   ```

7. Track drawer object masks in video if needed:
   ```bash
   python src/track_drawers.py
   ```



## Dependencies

The project depends on several external tools and packages, including:

- COLMAP
- Open3D
- PyTorch
- torchvision / torch
- OpenCV
- numpy
- scipy
- ultralytics (YOLO)
- Roboflow SDK
- GroundingDINO and Segment Anything Model (SAM)



