#!/usr/bin/env python3
"""
COLMAP Dense Reconstruction with SuperPoint + SuperGlue
FINAL FIXED VERSION: 
- Corrects Feature Scaling
- Prevents Image Dimension Mismatch
- Auto-cleans output folder
"""

import os
import subprocess
import numpy as np
import cv2
import torch
from pathlib import Path
import sqlite3
import shutil
from tqdm import tqdm

# --- CONFIGURATION ---
DATASET_ROOT = "./data"
COLMAP_BIN = "colmap-x64-windows-cuda/bin/colmap.exe"
SUPERGLUE_REPO = "https://github.com/magicleap/SuperGluePretrainedNetwork.git"

# --- HELPERS ---
def array_to_blob(array):
    return array.tobytes()

class SuperPointSuperGlueExtractor:
    def __init__(self, device='cuda'):
        self.device = device
        self.setup_superglue()
        
    def setup_superglue(self):
        superglue_path = Path("SuperGluePretrainedNetwork")
        if not superglue_path.exists():
            print("Downloading SuperGlue...")
            subprocess.run(["git", "clone", SUPERGLUE_REPO], check=True)
        
        import sys
        if str(superglue_path) not in sys.path:
            sys.path.insert(0, str(superglue_path))
        
        from models.matching import Matching
        
        config = {
            'superpoint': {
                'nms_radius': 4,
                'keypoint_threshold': 0.0003,
                'max_keypoints': -1
            },
            'superglue': {
                'weights': 'indoor',
                'sinkhorn_iterations': 20,
                'match_threshold': 0.2,
            }
        }
        self.matching = Matching(config).eval().to(self.device)
        print(f"✓ SuperPoint + SuperGlue loaded on {self.device}")
    
    def extract_features_image(self, image_path):
        # Read as Grayscale
        image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        if image is None: return None, None, None
        
        # 1. Capture Original Dimensions
        h_orig, w_orig = image.shape
        
        # Resize logic
        max_dim = 1600
        resize_scale_x = 1.0
        resize_scale_y = 1.0
        
        if max(h_orig, w_orig) > max_dim:
            scale = max_dim / max(h_orig, w_orig)
            new_w, new_h = int(w_orig * scale), int(h_orig * scale)
            image = cv2.resize(image, (new_w, new_h))
            
            # 2. Calculate the multiplier to get back to original size
            resize_scale_x = w_orig / new_w
            resize_scale_y = h_orig / new_h
        
        image_tensor = torch.from_numpy(image / 255.0).float()[None, None].to(self.device)
        
        with torch.no_grad():
            pred = self.matching.superpoint({'image': image_tensor})
        
        keypoints = pred['keypoints'][0].cpu().numpy()
        descriptors = pred['descriptors'][0].cpu().numpy().T
        scores = pred['scores'][0].cpu().numpy()
        
        # 3. Rescale Keypoints to Original Resolution (CRITICAL FIX)
        if resize_scale_x != 1.0 or resize_scale_y != 1.0:
            keypoints[:, 0] *= resize_scale_x
            keypoints[:, 1] *= resize_scale_y
        
        return keypoints, descriptors, scores

    def match_pair(self, img0_path, img1_path):
        image0 = cv2.imread(str(img0_path), cv2.IMREAD_GRAYSCALE)
        image1 = cv2.imread(str(img1_path), cv2.IMREAD_GRAYSCALE)
        if image0 is None or image1 is None: return None

        def prepare_tensor(img):
            h, w = img.shape
            max_dim = 1600
            if max(h, w) > max_dim:
                scale = max_dim / max(h, w)
                img = cv2.resize(img, (int(w * scale), int(h * scale)))
            return torch.from_numpy(img / 255.0).float()[None, None].to(self.device)

        input_data = {
            'image0': prepare_tensor(image0),
            'image1': prepare_tensor(image1)
        }
        
        with torch.no_grad():
            pred = self.matching(input_data)
        
        matches = pred['matches0'][0].cpu().numpy()
        confidence = pred['matching_scores0'][0].cpu().numpy()
        
        valid = matches > -1
        matches_list = np.stack([np.where(valid)[0], matches[valid]], axis=1)
        return matches_list, confidence[valid]

class ColmapDatabase:
    def __init__(self, database_path):
        self.connection = sqlite3.connect(database_path)
        self.create_tables()
    
    def create_tables(self):
        self.connection.executescript("""
            CREATE TABLE IF NOT EXISTS cameras (
                camera_id INTEGER PRIMARY KEY AUTOINCREMENT,
                model INTEGER NOT NULL, width INTEGER NOT NULL, height INTEGER NOT NULL,
                params BLOB NOT NULL, prior_focal_length INTEGER NOT NULL);
            CREATE TABLE IF NOT EXISTS images (
                image_id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL UNIQUE, camera_id INTEGER NOT NULL,
                prior_qw REAL, prior_qx REAL, prior_qy REAL, prior_qz REAL,
                prior_tx REAL, prior_ty REAL, prior_tz REAL,
                FOREIGN KEY(camera_id) REFERENCES cameras(camera_id));
            CREATE TABLE IF NOT EXISTS keypoints (
                image_id INTEGER PRIMARY KEY, rows INTEGER NOT NULL, cols INTEGER NOT NULL,
                data BLOB, FOREIGN KEY(image_id) REFERENCES images(image_id));
            CREATE TABLE IF NOT EXISTS descriptors (
                image_id INTEGER PRIMARY KEY, rows INTEGER NOT NULL, cols INTEGER NOT NULL,
                data BLOB, FOREIGN KEY(image_id) REFERENCES images(image_id));
            CREATE TABLE IF NOT EXISTS matches (
                pair_id INTEGER PRIMARY KEY, rows INTEGER NOT NULL, cols INTEGER NOT NULL,
                data BLOB);
            CREATE TABLE IF NOT EXISTS two_view_geometries (
                pair_id INTEGER PRIMARY KEY, rows INTEGER NOT NULL, cols INTEGER NOT NULL,
                data BLOB, config INTEGER NOT NULL, F BLOB, E BLOB, H BLOB);
        """)
        self.connection.commit()

    def add_camera(self, width, height):
        focal_length = max(width, height) * 1.2
        params = np.array([focal_length, width/2, height/2], dtype=np.float64)
        cursor = self.connection.execute(
            "INSERT INTO cameras (model, width, height, params, prior_focal_length) VALUES (?, ?, ?, ?, ?)",
            (0, width, height, array_to_blob(params), 1))
        return cursor.lastrowid

    def add_image(self, name, camera_id):
        cursor = self.connection.execute("INSERT INTO images (name, camera_id) VALUES (?, ?)", (name, camera_id))
        return cursor.lastrowid

    def add_keypoints(self, image_id, keypoints):
        self.connection.execute(
            "INSERT INTO keypoints (image_id, rows, cols, data) VALUES (?, ?, ?, ?)",
            (image_id, keypoints.shape[0], keypoints.shape[1], array_to_blob(keypoints.astype(np.float32))))

    def add_descriptors(self, image_id, descriptors):
        self.connection.execute(
            "INSERT INTO descriptors (image_id, rows, cols, data) VALUES (?, ?, ?, ?)",
            (image_id, descriptors.shape[0], descriptors.shape[1], array_to_blob(descriptors.astype(np.float32))))

    def add_matches(self, image_id1, image_id2, matches):
        pair_id = self.image_pair_to_id(image_id1, image_id2)
        self.connection.execute(
            "INSERT INTO matches (pair_id, rows, cols, data) VALUES (?, ?, ?, ?)",
            (pair_id, matches.shape[0], matches.shape[1], array_to_blob(matches.astype(np.uint32))))

    def add_two_view_geometry(self, image_id1, image_id2, matches, F):
        pair_id = self.image_pair_to_id(image_id1, image_id2)
        F_blob = array_to_blob(F.astype(np.float64))
        E_blob = array_to_blob(np.eye(3).astype(np.float64))
        H_blob = array_to_blob(np.eye(3).astype(np.float64))
        self.connection.execute(
            "INSERT INTO two_view_geometries (pair_id, rows, cols, data, config, F, E, H) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (pair_id, matches.shape[0], matches.shape[1], array_to_blob(matches.astype(np.uint32)), 2, F_blob, E_blob, H_blob))

    def image_pair_to_id(self, image_id1, image_id2):
        if image_id1 > image_id2: image_id1, image_id2 = image_id2, image_id1
        return image_id1 * 2147483647 + image_id2

    def commit(self):
        self.connection.commit()
    
    def close(self):
        self.connection.close()

def verify_matches_cv2(kp1, kp2, matches):
    if len(matches) < 15: return None, None
    pts1 = kp1[matches[:, 0]]
    pts2 = kp2[matches[:, 1]]
    F, mask = cv2.findFundamentalMat(pts1, pts2, cv2.FM_RANSAC, 3.0, 0.99)
    if F is None or mask is None: return None, None
    return matches[mask.ravel() == 1], F

def run_colmap_with_superglue(image_dir, output_dir):
    image_dir = str(Path(image_dir).resolve())
    output_dir = str(Path(output_dir).resolve())
    
    # === CRITICAL: FORCE CLEAN START ===
    if os.path.exists(output_dir):
        print(f"Removing old output directory: {output_dir}")
        shutil.rmtree(output_dir)
    os.makedirs(output_dir)
    os.makedirs(os.path.join(output_dir, "sparse"), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "dense"), exist_ok=True)

    database_path = os.path.join(output_dir, "database.db")
    db = ColmapDatabase(database_path)

    image_paths = sorted([p for p in Path(image_dir).iterdir() 
                          if p.is_file() and p.suffix.lower() in ['.jpg', '.png', '.jpeg']])
    if not image_paths: return

    print("\n=== 1. Feature Extraction ===")
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    extractor = SuperPointSuperGlueExtractor(device)
    
    # Init Camera (Width/Height from first image)
    first_img = cv2.imread(str(image_paths[0]))
    h, w = first_img.shape[:2]
    camera_id = db.add_camera(w, h)
    
    keypoints_cache = {} 
    image_id_map = {}

    for img_path in tqdm(image_paths, desc="Extracting"):
        kps, descs, scores = extractor.extract_features_image(img_path)
        if kps is None: continue
        
        image_id = db.add_image(img_path.name, camera_id)
        db.add_keypoints(image_id, kps)
        db.add_descriptors(image_id, descs)
        
        image_id_map[img_path] = image_id
        keypoints_cache[img_path] = kps 
        
    db.commit()

    print("\n=== 2. Matching & Geometric Verification ===")
    image_list = list(image_id_map.keys())
    match_counter = 0
    
    for i in tqdm(range(len(image_list)), desc="Matching"):
        for j in range(i + 1, len(image_list)):
            img0, img1 = image_list[i], image_list[j]
            matches_list, _ = extractor.match_pair(img0, img1)
            
            if len(matches_list) < 15: continue
            
            inlier_matches, F = verify_matches_cv2(keypoints_cache[img0], keypoints_cache[img1], matches_list)
            
            if inlier_matches is None or len(inlier_matches) < 15: continue
                
            id1, id2 = image_id_map[img0], image_id_map[img1]
            db.add_matches(id1, id2, matches_list)
            db.add_two_view_geometry(id1, id2, inlier_matches, F)
            match_counter += 1
            if match_counter % 100 == 0: db.commit()

    db.commit()
    db.close()

    print("\n=== 3. Sparse Reconstruction ===")
    sparse_path = os.path.join(output_dir, "sparse")
    subprocess.run([
        COLMAP_BIN, "mapper",
        "--database_path", database_path,
        "--image_path", image_dir,
        "--output_path", sparse_path,
        "--Mapper.ba_global_function_tolerance", "0.000001", 
    ], check=True)

    print("\n=== 4. Image Undistortion ===")
    dense_path = os.path.join(output_dir, "dense")
    # REMOVED --max_image_size TO PREVENT 2160 vs 1125 MISMATCH
    subprocess.run([
        COLMAP_BIN, "image_undistorter",
        "--image_path", image_dir,
        "--input_path", os.path.join(sparse_path, "0"),
        "--output_path", dense_path,
        "--output_type", "COLMAP"
    ], check=True)

    print("\n=== 5. Dense Reconstruction ===")
    subprocess.run([
        COLMAP_BIN, "patch_match_stereo",
        "--workspace_path", dense_path,
        "--workspace_format", "COLMAP",
        "--PatchMatchStereo.geom_consistency", "true"
    ], check=True)

    subprocess.run([
        COLMAP_BIN, "stereo_fusion",
        "--workspace_path", dense_path,
        "--workspace_format", "COLMAP",
        "--input_type", "geometric",
        "--output_path", os.path.join(dense_path, "fused.ply")
    ], check=True)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_root", default=DATASET_ROOT)
    args = parser.parse_args()
    
    folders = [f.path for f in os.scandir(args.dataset_root) if f.is_dir()]
    for folder in folders:
        try:
            print(f"Processing {folder}...")
            run_colmap_with_superglue(folder, f"{folder}_reconstruction")
        except Exception as e:
            print(f"Error: {e}")