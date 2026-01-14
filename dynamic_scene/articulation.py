import open3d as o3d
import numpy as np
import json
import os

class ArticulatedCabinetMapper:
    def __init__(self, base_ply, drawer_plys, output_dir="output"):
        self.base_ply = base_ply
        self.drawer_plys = drawer_plys
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        
        self.base_cloud = o3d.io.read_point_cloud(base_ply)
        self.extracted_drawers = []
        self.articulation_params = []
        
    def extract_drawer(self, drawer_aligned_ply, distance_thresh=0.5):
        drawer_scene = o3d.io.read_point_cloud(drawer_aligned_ply)
        
        dists = drawer_scene.compute_point_cloud_distance(self.base_cloud)
        dists = np.asarray(dists)
        
        mask = dists > distance_thresh
        drawer_only = drawer_scene.select_by_index(np.where(mask)[0])
        
        drawer_only, _ = drawer_only.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
        
        # Keep top N clusters
        drawer_only = self.keep_top_clusters(drawer_only)
        
        return drawer_only
    
    def keep_top_clusters(self, pcd, eps=0.05, min_points=10, top_n=90):
        """
        Keep the top N largest clusters
        """
        if len(pcd.points) < min_points:
            return pcd
        
        print(f"    Clustering {len(pcd.points)} points...")
        labels = np.array(pcd.cluster_dbscan(eps=eps, min_points=min_points, print_progress=False))
        
        if labels.max() < 0:
            print("    No clusters found")
            return pcd
        
        unique_labels, counts = np.unique(labels[labels >= 0], return_counts=True)
        print(f"    Found {len(unique_labels)} clusters")
        
        # Sort by size descending, keep top N
        sorted_indices = np.argsort(-counts)[:top_n]
        keep_labels = unique_labels[sorted_indices]
        keep_counts = counts[sorted_indices]
        
        print(f"    Keeping top {len(keep_labels)} clusters with {keep_counts} points")
        
        mask = np.isin(labels, keep_labels)
        result = pcd.select_by_index(np.where(mask)[0])
        
        return result
    
    def extract_all_drawers(self, distance_thresh=0.5):
        print("=== Extracting Drawers ===\n")
        
        for i, ply_path in enumerate(self.drawer_plys):
            print(f"Drawer {i+1}: {ply_path}")
            
            drawer = self.extract_drawer(ply_path, distance_thresh)
            print(f"  Final points: {len(drawer.points)}\n")
            
            self.extracted_drawers.append(drawer)
            
            save_path = os.path.join(self.output_dir, f"drawer_{i+1}.ply")
            o3d.io.write_point_cloud(save_path, drawer)
        
        return self.extracted_drawers
    
    def estimate_articulation(self):
        print("=== Estimating Articulation ===\n")
        
        base_bbox = self.base_cloud.get_axis_aligned_bounding_box()
        
        for i, drawer in enumerate(self.extracted_drawers):
            print(f"Drawer {i+1}:")
            
            open_centroid = np.mean(np.asarray(drawer.points), axis=0)
            drawer_bbox = drawer.get_axis_aligned_bounding_box()
            
            search_min = np.array([
                drawer_bbox.min_bound[0] - 0.1,
                drawer_bbox.min_bound[1] - 0.05,
                base_bbox.min_bound[2]
            ])
            search_max = np.array([
                drawer_bbox.max_bound[0] + 0.1,
                drawer_bbox.max_bound[1] + 0.05,
                base_bbox.max_bound[2]
            ])
            
            search_box = o3d.geometry.AxisAlignedBoundingBox(search_min, search_max)
            slot_region = self.base_cloud.crop(search_box)
            
            if len(slot_region.points) > 100:
                closed_centroid = np.mean(np.asarray(slot_region.points), axis=0)
                translation = open_centroid - closed_centroid
                distance = np.linalg.norm(translation)
                axis = translation / distance if distance > 0.01 else np.array([0, 0, -1])
            else:
                print("  Warning: couldn't find slot")
                axis = np.array([0, 0, -1])
                distance = 0.3
                closed_centroid = open_centroid.copy()
            
            print(f"  Axis: {axis}")
            print(f"  Distance: {distance:.3f} m\n")
            
            self.articulation_params.append({
                "id": f"drawer_{i+1}",
                "joint_type": "prismatic",
                "axis": axis.tolist(),
                "range": [0.0, float(distance)],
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
        
        return scene_graph
    
    def visualize(self):
        base_vis = o3d.geometry.PointCloud(self.base_cloud)
        base_vis.paint_uniform_color([0.5, 0.5, 0.5])
        
        clouds = [base_vis]
        colors = [[1,0,0], [0,1,0], [0,0,1], [1,1,0]]
        
        for i, drawer in enumerate(self.extracted_drawers):
            d = o3d.geometry.PointCloud(drawer)
            d.paint_uniform_color(colors[i % len(colors)])
            clouds.append(d)
        
        o3d.visualization.draw_geometries(clouds)
    
    def run(self, distance_thresh=0.5):
        self.extract_all_drawers(distance_thresh)
        self.estimate_articulation()
        scene_graph = self.build_scene_graph()
        self.visualize()
        return scene_graph


if __name__ == "__main__":
    mapper = ArticulatedCabinetMapper(
        base_ply="data/base_reconstruction/dense/fused.ply",
        drawer_plys=[
            "data/1_reconstruction/dense/aligned.ply",
            "data/2_reconstruction/dense/aligned.ply", 
            "data/4_reconstruction/dense/aligned.ply",
        ],
        output_dir="cabinet_map"
    )
    
    scene_graph = mapper.run(distance_thresh=0.5)
    print(json.dumps(scene_graph, indent=2))