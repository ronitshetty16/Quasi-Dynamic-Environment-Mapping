import open3d as o3d
import copy
import numpy as np
import os

# --- CONFIGURATION ---
DATASET_ROOT = r"data/"
BASE_NAME = "base_reconstruction"
DRAWER_FOLDERS = ["1_reconstruction", "2_reconstruction", "4_reconstruction"]
# ---------------------


def visualize_colmap_style(geometries, window_name="Open3D", point_size=1.0, bg_color=None):
    """COLMAP-style visualization"""
    if bg_color is None:
        bg_color = [0.1, 0.1, 0.1]
    
    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name=window_name, width=1600, height=1200)
    
    for geom in geometries:
        vis.add_geometry(geom)
    
    opt = vis.get_render_option()
    opt.point_size = point_size
    opt.background_color = np.array(bg_color)
    opt.light_on = False
    
    ctr = vis.get_view_control()
    ctr.set_zoom(0.8)
    
    vis.run()
    vis.destroy_window()


def visualize_alignment_interactive(clouds, names, window_name="Alignment Viewer"):
    """
    Interactive visualization with controls:
    - [/]: Point size
    - B: Toggle background
    - L: Toggle lighting  
    - 0-9: Toggle individual clouds visibility
    - R: Reset view
    """
    vis = o3d.visualization.VisualizerWithKeyCallback()
    vis.create_window(window_name=window_name, width=1600, height=1200)
    
    for cloud in clouds:
        vis.add_geometry(cloud)
    
    opt = vis.get_render_option()
    opt.point_size = 1.0
    opt.background_color = np.array([0.1, 0.1, 0.1])
    opt.light_on = False
    
    # Track visibility state
    visibility = [True] * len(clouds)
    bg_dark = [True]
    
    def decrease_point_size(vis):
        opt.point_size = max(0.5, opt.point_size - 0.5)
        print(f"Point size: {opt.point_size}")
        return False
    
    def increase_point_size(vis):
        opt.point_size = min(10.0, opt.point_size + 0.5)
        print(f"Point size: {opt.point_size}")
        return False
    
    def toggle_lighting(vis):
        opt.light_on = not opt.light_on
        print(f"Lighting: {'ON' if opt.light_on else 'OFF'}")
        return False
    
    def toggle_background(vis):
        if bg_dark[0]:
            opt.background_color = np.array([1.0, 1.0, 1.0])
        else:
            opt.background_color = np.array([0.1, 0.1, 0.1])
        bg_dark[0] = not bg_dark[0]
        return False
    
    def make_toggle_cloud(idx):
        def toggle(vis):
            if idx >= len(clouds):
                return False
            visibility[idx] = not visibility[idx]
            if visibility[idx]:
                vis.add_geometry(clouds[idx], reset_bounding_box=False)
                print(f"Showing: {names[idx]}")
            else:
                vis.remove_geometry(clouds[idx], reset_bounding_box=False)
                print(f"Hiding: {names[idx]}")
            return False
        return toggle
    
    vis.register_key_callback(ord('['), decrease_point_size)
    vis.register_key_callback(ord(']'), increase_point_size)
    vis.register_key_callback(ord('L'), toggle_lighting)
    vis.register_key_callback(ord('B'), toggle_background)
    
    # Register 0-9 for toggling clouds
    for i in range(min(10, len(clouds))):
        vis.register_key_callback(ord(str(i)), make_toggle_cloud(i))
    
    print("\n" + "="*50)
    print("CONTROLS")
    print("="*50)
    print("[/]  : Decrease/Increase point size")
    print("L    : Toggle lighting")
    print("B    : Toggle background (dark/white)")
    print("-"*50)
    print("CLOUDS (press number to toggle):")
    for i, name in enumerate(names[:10]):
        print(f"  {i}  : {name}")
    print("="*50 + "\n")
    
    vis.run()
    vis.destroy_window()


def visualize_registration_progress(source, target, transformation, iteration_name=""):
    """Show before/after alignment comparison"""
    source_temp = copy.deepcopy(source)
    target_temp = copy.deepcopy(target)
    
    # Before: source in red, target in original colors or gray
    if not target_temp.has_colors():
        target_temp.paint_uniform_color([0.5, 0.5, 0.5])
    
    source_before = copy.deepcopy(source)
    if not source_before.has_colors():
        source_before.paint_uniform_color([1.0, 0.3, 0.3])
    
    # After: apply transformation
    source_temp.transform(transformation)
    
    print(f"\n{iteration_name} - Close window to continue...")
    visualize_colmap_style(
        [target_temp, source_temp],
        window_name=f"{iteration_name} - Aligned Result",
        point_size=1.0
    )


def get_adaptive_voxel_size(pcd, division_factor=50):
    bbox = pcd.get_axis_aligned_bounding_box()
    max_extent = max(bbox.get_extent())
    voxel_size = max_extent / division_factor
    print(f"   [Auto-Scale] Object Size: {max_extent:.2f}, Voxel Size: {voxel_size:.4f}")
    return voxel_size


def preprocess_point_cloud(pcd, voxel_size):
    pcd_down = pcd.voxel_down_sample(voxel_size)
    radius_normal = voxel_size * 2
    pcd_down.estimate_normals(
        o3d.geometry.KDTreeSearchParamHybrid(radius=radius_normal, max_nn=30)
    )
    radius_feature = voxel_size * 5
    pcd_fpfh = o3d.pipelines.registration.compute_fpfh_feature(
        pcd_down,
        o3d.geometry.KDTreeSearchParamHybrid(radius=radius_feature, max_nn=100)
    )
    return pcd_down, pcd_fpfh


def execute_fast_global_registration(source_down, target_down, source_fpfh, target_fpfh, voxel_size):
    distance_threshold = voxel_size * 1.5
    result = o3d.pipelines.registration.registration_ransac_based_on_feature_matching(
        source_down, target_down,
        source_fpfh, target_fpfh, True,
        distance_threshold,
        o3d.pipelines.registration.TransformationEstimationPointToPoint(with_scaling=True),
        3, [
            o3d.pipelines.registration.CorrespondenceCheckerBasedOnEdgeLength(0.9),
            o3d.pipelines.registration.CorrespondenceCheckerBasedOnDistance(distance_threshold)
        ],
        o3d.pipelines.registration.RANSACConvergenceCriteria(400000, 0.999)
    )
    return result


def main():
    # 1. Load Base
    base_path = os.path.join(DATASET_ROOT, BASE_NAME, "dense", "fused.ply")
    print(f"Loading Base: {base_path}")
    target = o3d.io.read_point_cloud(base_path)

    voxel_size = get_adaptive_voxel_size(target, division_factor=60)
    target_down, target_fpfh = preprocess_point_cloud(target, voxel_size)

    aligned_clouds = [target]
    cloud_names = ["Base"]

    # Merged cloud (start with base)
    combined_cloud = copy.deepcopy(target)

    for d_name in DRAWER_FOLDERS:
        ply_path = os.path.join(DATASET_ROOT, d_name, "dense", "fused.ply")
        if not os.path.exists(ply_path):
            continue
        
        print(f"\n--- Processing {d_name} ---")
        source = o3d.io.read_point_cloud(ply_path)

        source_down, source_fpfh = preprocess_point_cloud(source, voxel_size)

        print("   Running Fast Alignment (RANSAC)...")
        result_ransac = execute_fast_global_registration(
            source_down, target_down, source_fpfh, target_fpfh, voxel_size
        )

        print(f"   Alignment Score: {result_ransac.fitness:.4f}")

        # Apply transformation
        source.transform(result_ransac.transformation)

        # Save individual aligned cloud
        save_path = os.path.join(DATASET_ROOT, d_name, "dense", "aligned.ply")
        o3d.io.write_point_cloud(save_path, source)

        aligned_clouds.append(source)
        cloud_names.append(d_name)

        combined_cloud += source

    # Save final merged PLY
    final_save_path = "final_merged.ply"
    o3d.io.write_point_cloud(final_save_path, combined_cloud)
    print(f"\n✅ Final merged point cloud saved at:\n   {final_save_path}")

    # --- COLMAP-style Interactive Visualization ---
    print("\nLaunching interactive viewer...")
    visualize_alignment_interactive(aligned_clouds, cloud_names, "Aligned Point Clouds")


if __name__ == "__main__":
    main()



# import open3d as o3d
# import numpy as np

# def extract_drawer_v2(base_ply, drawer_aligned_ply, distance_thresh=0.05):
#     base = o3d.io.read_point_cloud(base_ply)
#     drawer_scene = o3d.io.read_point_cloud(drawer_aligned_ply)
    
#     # Compute distances from drawer_scene to base
#     dists = drawer_scene.compute_point_cloud_distance(base)
#     dists = np.asarray(dists)
    
#     # Keep points that are FAR from base (i.e., new geometry)
#     mask = dists > distance_thresh
    
#     drawer_only = drawer_scene.select_by_index(np.where(mask)[0])
    
#     # Remove outliers
#     drawer_only, _ = drawer_only.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
    
#     return drawer_only

# drawer1 = extract_drawer_v2(
#     "data/base_reconstruction/dense/fused.ply",
#     "data/2_reconstruction/dense/aligned.ply",
#     distance_thresh=0.5  # try 0.03, 0.05, 0.07
# )

# o3d.io.write_point_cloud("drawer1_only_v2.ply", drawer1)
# o3d.visualization.draw_geometries([drawer1])


# # Create a visualizer object
# vis = o3d.visualization.Visualizer()
# vis.create_window()

# # Add the point cloud
# vis.add_geometry(drawer1)

# # Get the render options and change them
# opt = vis.get_render_option()
# opt.background_color = np.asarray([0, 0, 0]) # Set background to white (or [0,0,0] for black)
# opt.point_size = 1.0                         # Set point size (COLMAP uses small points)
# opt.light_on = False                         # CRITICAL: Disable lighting to see raw colors

# # Run the visualizer
# vis.run()
# vis.destroy_window()
