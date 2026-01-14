import os
import subprocess
import time

# --- CONFIGURATION ---
# Path where your folders (0_closed, 1_drawer_1...) are located
DATASET_ROOT = "segmented/" 

# COLMAP executable command (usually just 'colmap' if in PATH)
COLMAP_BIN = r"F:\downloadds\Compressed\colmap-x64-windows-cuda\bin\colmap.exe" 
# ---------------------

def run_colmap_dense(image_dir, output_dir):
    """
    Runs the complete COLMAP pipeline to generate a dense point cloud.
    """
    database_path = os.path.join(output_dir, "database.db")
    sparse_path = os.path.join(output_dir, "sparse")
    dense_path = os.path.join(output_dir, "dense")

    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(sparse_path, exist_ok=True)
    os.makedirs(dense_path, exist_ok=True)

    print(f"--- Processing: {image_dir} ---")

    # 1. Feature Extractor
    print("1. Extracting Features...")
    subprocess.run([COLMAP_BIN, "feature_extractor", 
                    "--database_path", database_path, 
                    "--image_path", image_dir], check=True)

    # 2. Exhaustive Matcher (Good for small datasets < 100 images)
    print("2. Matching Features...")
    subprocess.run([COLMAP_BIN, "exhaustive_matcher", 
                    "--database_path", database_path], check=True)

    # 3. Mapper (Sparse Reconstruction)
    print("3. Running Sparse Mapper...")
    subprocess.run([COLMAP_BIN, "mapper", 
                    "--database_path", database_path, 
                    "--image_path", image_dir,
                    "--output_path", sparse_path], check=True)

    # 4. Image Undistorter (Prep for Dense)
    print("4. Undistorting Images...")
    subprocess.run([COLMAP_BIN, "image_undistorter", 
                    "--image_path", image_dir, 
                    "--input_path", os.path.join(sparse_path, "0"), 
                    "--output_path", dense_path,
                    "--output_type", "COLMAP", 
                    "--max_image_size", "2000"], check=True)

    # 5. Patch Match Stereo (Depth Estimation)
    print("5. Computing Dense Depth...")
    subprocess.run([COLMAP_BIN, "patch_match_stereo", 
                    "--workspace_path", dense_path, 
                    "--workspace_format", "COLMAP", 
                    "--PatchMatchStereo.geom_consistency", "true"], check=True)

    # 6. Stereo Fusion (Create PLY)
    print("6. Fusing into Point Cloud...")
    ply_output = os.path.join(dense_path, "fused.ply")
    subprocess.run([COLMAP_BIN, "stereo_fusion", 
                    "--workspace_path", dense_path, 
                    "--workspace_format", "COLMAP", 
                    "--input_type", "geometric",
                    "--output_path", ply_output], check=True)
    
    print(f"DONE. Dense cloud saved to: {ply_output}\n")

def main():
    # List all subfolders (0_closed, 1_drawer_1, etc.)
    subfolders = [f.path for f in os.scandir(DATASET_ROOT) if f.is_dir()]
    
    for folder in subfolders:
        folder_name = os.path.basename(folder)
        output_dir = os.path.join(DATASET_ROOT, f"{folder_name}_reconstruction")
        
        try:
            run_colmap_dense(folder, output_dir)
        except subprocess.CalledProcessError as e:
            print(f"ERROR processing {folder_name}: {e}")

if __name__ == "__main__":
    main()