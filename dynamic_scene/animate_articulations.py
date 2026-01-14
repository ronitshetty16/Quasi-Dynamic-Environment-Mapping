import open3d as o3d
import numpy as np
import json
import os
import time


def visualize_colmap_style(geometries, window_name="Open3D", point_size=1.0):
    """
    COLMAP-style visualization settings for Open3D
    """
    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name=window_name, width=1600, height=1200)
    
    for geom in geometries:
        vis.add_geometry(geom)
    
    opt = vis.get_render_option()
    opt.point_size = point_size
    opt.background_color = np.array([0.1, 0.1, 0.1])
    opt.point_show_normal = False
    opt.light_on = False
    
    ctr = vis.get_view_control()
    ctr.set_zoom(0.8)
    
    vis.run()
    vis.destroy_window()


def visualize_colmap_style_interactive(base, drawers, drawer_states_ref, set_drawer_state_fn, window_name="Interactive"):
    """
    COLMAP-style interactive visualization with keyboard controls
    """
    vis = o3d.visualization.VisualizerWithKeyCallback()
    vis.create_window(window_name=window_name, width=1600, height=1200)
    
    vis.add_geometry(base)
    for drawer in drawers:
        vis.add_geometry(drawer)
    
    opt = vis.get_render_option()
    opt.point_size = 1.0
    opt.background_color = np.array([0.1, 0.1, 0.1])
    opt.light_on = False
    
    def make_toggle(idx):
        def toggle(vis):
            current = drawer_states_ref[idx]
            target = 0.0 if current > 0.5 else 1.0
            for i in range(21):
                t = i / 20
                state = current + (target - current) * t
                set_drawer_state_fn(idx, state)
                vis.update_geometry(drawers[idx])
                vis.poll_events()
                vis.update_renderer()
                time.sleep(0.02)
            return False
        return toggle
    
    for i in range(len(drawers)):
        vis.register_key_callback(ord(str(i + 1)), make_toggle(i))
    
    def decrease_point_size(vis):
        opt = vis.get_render_option()
        opt.point_size = max(0.5, opt.point_size - 0.5)
        print(f"Point size: {opt.point_size}")
        return False
    
    def increase_point_size(vis):
        opt = vis.get_render_option()
        opt.point_size = min(10.0, opt.point_size + 0.5)
        print(f"Point size: {opt.point_size}")
        return False
    
    vis.register_key_callback(ord('['), decrease_point_size)
    vis.register_key_callback(ord(']'), increase_point_size)
    
    def toggle_lighting(vis):
        opt = vis.get_render_option()
        opt.light_on = not opt.light_on
        print(f"Lighting: {'ON' if opt.light_on else 'OFF'}")
        return False
    
    vis.register_key_callback(ord('L'), toggle_lighting)
    
    bg_dark = [True]
    def toggle_background(vis):
        opt = vis.get_render_option()
        if bg_dark[0]:
            opt.background_color = np.array([1.0, 1.0, 1.0])
        else:
            opt.background_color = np.array([0.1, 0.1, 0.1])
        bg_dark[0] = not bg_dark[0]
        return False
    
    vis.register_key_callback(ord('B'), toggle_background)
    
    print("\n=== Controls ===")
    print("1-3: Toggle drawers")
    print("[/]: Decrease/Increase point size")
    print("L: Toggle lighting")
    print("B: Toggle background (dark/white)")
    print("================\n")
    
    vis.run()
    vis.destroy_window()


class ArticulatedCabinetMapper:
    def __init__(self, base_ply, drawer_plys, output_dir="output"):
        self.base_ply = base_ply
        self.drawer_plys = drawer_plys
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        
        self.base_cloud = o3d.io.read_point_cloud(base_ply)
        self.base_bbox = self.base_cloud.get_axis_aligned_bounding_box()
        
        self.extracted_drawers = []
        self.articulation_params = []
        
    def extract_drawer(self, drawer_aligned_ply, distance_thresh=0.5):
        drawer_scene = o3d.io.read_point_cloud(drawer_aligned_ply)
        
        has_colors = drawer_scene.has_colors()
        print(f"    Source has colors: {has_colors}")
        
        dists = drawer_scene.compute_point_cloud_distance(self.base_cloud)
        dists = np.asarray(dists)
        
        mask = dists > distance_thresh
        indices = np.where(mask)[0]
        drawer_only = drawer_scene.select_by_index(indices)
        
        drawer_only, inlier_indices = drawer_only.remove_statistical_outlier(
            nb_neighbors=20, std_ratio=2.0
        )
        
        drawer_only = self.crop_to_cabinet_region(drawer_only)
        drawer_only = self.keep_top_clusters(drawer_only)
        
        print(f"    Final has colors: {drawer_only.has_colors()}")
        
        return drawer_only
    
    def crop_to_cabinet_region(self, pcd, margin=0.0):
        min_bound = self.base_bbox.min_bound.copy()
        max_bound = self.base_bbox.max_bound.copy()
        
        min_bound[0] -= margin
        max_bound[0] += margin
        min_bound[1] -= margin
        max_bound[1] += margin
        min_bound[2] -= 4.0
        max_bound[2] += 0.5
        
        crop_box = o3d.geometry.AxisAlignedBoundingBox(min_bound, max_bound)
        cropped = pcd.crop(crop_box)
        
        print(f"    Cropped: {len(pcd.points)} -> {len(cropped.points)} points")
        return cropped
    
    def keep_top_clusters(self, pcd, eps=0.05, min_points=10, top_n=90):
        if len(pcd.points) < min_points:
            return pcd
        
        labels = np.array(pcd.cluster_dbscan(eps=eps, min_points=min_points, print_progress=False))
        
        if labels.max() < 0:
            return pcd
        
        unique_labels, counts = np.unique(labels[labels >= 0], return_counts=True)
        sorted_indices = np.argsort(-counts)[:top_n]
        keep_labels = unique_labels[sorted_indices]
        
        mask = np.isin(labels, keep_labels)
        return pcd.select_by_index(np.where(mask)[0])
    
    def extract_all_drawers(self, distance_thresh=0.5):
        print("=== Extracting Drawers ===\n")
        print(f"Cabinet bounding box:")
        print(f"  Min: {self.base_bbox.min_bound}")
        print(f"  Max: {self.base_bbox.max_bound}\n")
        
        for i, ply_path in enumerate(self.drawer_plys):
            print(f"Drawer {i+1}: {ply_path}")
            drawer = self.extract_drawer(ply_path, distance_thresh)
            print(f"  Final points: {len(drawer.points)}\n")
            
            self.extracted_drawers.append(drawer)
            
            save_path = os.path.join(self.output_dir, f"drawer_{i+1}.ply")
            o3d.io.write_point_cloud(save_path, drawer)
        
        return self.extracted_drawers
    
    def estimate_articulation(self, slide_distance=3.0):
        print("=== Estimating Articulation ===\n")
        slide_axis = np.array([0, 0, 1])
        
        for i, drawer in enumerate(self.extracted_drawers):
            print(f"Drawer {i+1}:")
            open_centroid = np.mean(np.asarray(drawer.points), axis=0)
            closed_centroid = open_centroid + slide_axis * slide_distance
            
            print(f"  Open centroid: {open_centroid}")
            print(f"  Closed centroid: {closed_centroid}")
            print(f"  Slide distance: {slide_distance}\n")
            
            self.articulation_params.append({
                "id": f"drawer_{i+1}",
                "joint_type": "prismatic",
                "axis": slide_axis.tolist(),
                "range": [0.0, float(slide_distance)],
                "open_centroid": open_centroid.tolist(),
                "closed_centroid": closed_centroid.tolist()
            })
        
        return self.articulation_params
    
    def build_scene_graph(self):
        scene_graph = {
            "name": "articulated_cabinet",
            "base": {"geometry": self.base_ply},
            "drawers": self.articulation_params
        }
        
        save_path = os.path.join(self.output_dir, "scene_graph.json")
        with open(save_path, "w") as f:
            json.dump(scene_graph, f, indent=2)
        
        print(f"Scene graph saved: {save_path}")
        return scene_graph
    
    def visualize_individual_drawers(self, use_original_colors=True):
        """Visualize each drawer extraction separately with base for reference"""
        print("\n=== Visualizing Individual Drawer Extractions ===\n")
        
        false_colors = [[1,0,0], [0,1,0], [0,0,1], [1,1,0], [1,0,1], [0,1,1]]
        
        for i, drawer in enumerate(self.extracted_drawers):
            print(f"Showing Drawer {i+1} extraction...")
            
            # Create base visualization (dimmed for context)
            base_vis = o3d.geometry.PointCloud(self.base_cloud)
            base_vis.paint_uniform_color([0.3, 0.3, 0.3])  # Dimmed gray
            
            # Create drawer visualization
            drawer_vis = o3d.geometry.PointCloud(drawer)
            if not use_original_colors or not drawer.has_colors():
                drawer_vis.paint_uniform_color(false_colors[i % len(false_colors)])
            
            visualize_colmap_style(
                [base_vis, drawer_vis],
                window_name=f"Drawer {i+1} Extraction ({len(drawer.points)} points)",
                point_size=1.0
            )
    
    def visualize_individual_drawers_only(self, use_original_colors=True):
        """Visualize each drawer extraction alone (no base)"""
        print("\n=== Visualizing Individual Drawers (Isolated) ===\n")
        
        false_colors = [[1,0,0], [0,1,0], [0,0,1], [1,1,0], [1,0,1], [0,1,1]]
        
        for i, drawer in enumerate(self.extracted_drawers):
            print(f"Showing Drawer {i+1} only...")
            
            drawer_vis = o3d.geometry.PointCloud(drawer)
            if not use_original_colors or not drawer.has_colors():
                drawer_vis.paint_uniform_color(false_colors[i % len(false_colors)])
            
            # Add bounding box for reference
            bbox = drawer_vis.get_axis_aligned_bounding_box()
            bbox.color = (1, 1, 1)
            
            visualize_colmap_style(
                [drawer_vis, bbox],
                window_name=f"Drawer {i+1} Only ({len(drawer.points)} points)",
                point_size=1.5
            )
    
    def visualize_all_combined(self, use_original_colors=True):
        """Visualize all drawers combined with base"""
        clouds = []
        
        base_vis = o3d.geometry.PointCloud(self.base_cloud)
        if not use_original_colors or not self.base_cloud.has_colors():
            base_vis.paint_uniform_color([0.5, 0.5, 0.5])
        clouds.append(base_vis)
        
        false_colors = [[1,0,0], [0,1,0], [0,0,1], [1,1,0], [1,0,1], [0,1,1]]
        for i, drawer in enumerate(self.extracted_drawers):
            d = o3d.geometry.PointCloud(drawer)
            if not use_original_colors or not drawer.has_colors():
                d.paint_uniform_color(false_colors[i % len(false_colors)])
            clouds.append(d)
        
        title = "Original Colors" if use_original_colors else "False Colors"
        visualize_colmap_style(clouds, window_name=f"All Drawers Combined ({title})")
    
    def visualize(self, use_original_colors=True, show_individual=True, show_isolated=False):
        """
        Main visualization method with options
        
        Args:
            use_original_colors: Use original colors from PLY files
            show_individual: Show each drawer with base for context
            show_isolated: Show each drawer alone without base
        """
        if show_isolated:
            self.visualize_individual_drawers_only(use_original_colors)
        
        if show_individual:
            self.visualize_individual_drawers(use_original_colors)
        
        # Always show combined view at the end
        self.visualize_all_combined(use_original_colors)
    
    def run(self, distance_thresh=0.5, slide_distance=3.0, use_original_colors=True,
            show_individual=True, show_isolated=False):
        self.extract_all_drawers(distance_thresh)
        self.visualize(
            use_original_colors=use_original_colors,
            show_individual=show_individual,
            show_isolated=show_isolated
        )
        self.estimate_articulation(slide_distance)
        return self.build_scene_graph()


class ArticulatedCabinet:
    def __init__(self, base_ply, drawer_plys, scene_graph_path):
        with open(scene_graph_path, 'r') as f:
            self.scene_graph = json.load(f)
        
        self.base = o3d.io.read_point_cloud(base_ply)
        
        self.drawers_original_points = []
        self.drawers_original_colors = []
        self.drawers_current = []
        
        for ply_path in drawer_plys:
            cloud = o3d.io.read_point_cloud(ply_path)
            self.drawers_original_points.append(np.asarray(cloud.points).copy())
            if cloud.has_colors():
                self.drawers_original_colors.append(np.asarray(cloud.colors).copy())
            else:
                self.drawers_original_colors.append(None)
            self.drawers_current.append(cloud)
        
        self.drawer_states = [1.0] * len(self.drawers_original_points)
    
    def set_drawer_state(self, drawer_idx, open_amount):
        if drawer_idx >= len(self.scene_graph["drawers"]):
            return
        
        params = self.scene_graph["drawers"][drawer_idx]
        open_centroid = np.array(params["open_centroid"])
        closed_centroid = np.array(params["closed_centroid"])
        direction = closed_centroid - open_centroid
        translation = direction * (1.0 - open_amount)
        
        new_points = self.drawers_original_points[drawer_idx] + translation
        self.drawers_current[drawer_idx].points = o3d.utility.Vector3dVector(new_points)
        
        self.drawer_states[drawer_idx] = open_amount


def test_and_interactive(base_ply, drawer_plys, scene_graph_path, use_original_colors=True):
    cabinet = ArticulatedCabinet(base_ply, drawer_plys, scene_graph_path)
    
    if not use_original_colors:
        false_colors = [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, 0, 1]]
        for i, drawer in enumerate(cabinet.drawers_current):
            drawer.paint_uniform_color(false_colors[i % len(false_colors)])
        cabinet.base.paint_uniform_color([0.5, 0.5, 0.5])
    else:
        if not cabinet.base.has_colors():
            cabinet.base.paint_uniform_color([0.5, 0.5, 0.5])
    
    print("Showing OPEN state...")
    for i in range(len(cabinet.drawers_current)):
        cabinet.set_drawer_state(i, 1.0)
    visualize_colmap_style(
        [cabinet.base] + cabinet.drawers_current,
        window_name="OPEN",
        point_size=1.0
    )
    
    print("Showing CLOSED state...")
    for i in range(len(cabinet.drawers_current)):
        cabinet.set_drawer_state(i, 0.0)
    visualize_colmap_style(
        [cabinet.base] + cabinet.drawers_current,
        window_name="CLOSED",
        point_size=1.0
    )
    
    for i in range(len(cabinet.drawers_current)):
        cabinet.set_drawer_state(i, 1.0)
    
    visualize_colmap_style_interactive(
        cabinet.base,
        cabinet.drawers_current,
        cabinet.drawer_states,
        cabinet.set_drawer_state,
        window_name="Interactive - Press 1-3 for drawers, [/] for point size, L for lighting, B for background"
    )

if __name__ == "__main__":
    # Step 1: Extract and map
    mapper = ArticulatedCabinetMapper(
        base_ply="data/base_reconstruction/dense/fused.ply",
        drawer_plys=[
            "data/1_reconstruction/dense/aligned.ply",
            "data/2_reconstruction/dense/aligned.ply", 
            "data/4_reconstruction/dense/aligned.ply"
        ],
        output_dir="cabinet_map"
    )
    
    scene_graph = mapper.run(
        distance_thresh=0.5, 
        slide_distance=3.0,
        use_original_colors=True,
        show_individual=True,   # Show each drawer with base context
        show_isolated=False     # Set True to also show drawers alone
    )
    print(json.dumps(scene_graph, indent=2))
    
    # Step 2: Interactive test
    test_and_interactive(
        base_ply="data/base_reconstruction/dense/fused.ply",
        drawer_plys=[
            "cabinet_map/drawer_1.ply",
            "cabinet_map/drawer_2.ply",
            "cabinet_map/drawer_3.ply",
        ],
        scene_graph_path="cabinet_map/scene_graph.json",
        use_original_colors=True
    )