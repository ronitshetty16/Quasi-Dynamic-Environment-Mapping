import open3d as o3d
import numpy as np
import json
import os
import struct
import collections
from scipy.spatial.transform import Rotation as R

# ============ COLMAP READERS ============

CameraModel = collections.namedtuple("CameraModel", ["model_id", "model_name", "num_params"])
Camera = collections.namedtuple("Camera", ["id", "model", "width", "height", "params"])
BaseImage = collections.namedtuple("Image", ["id", "qvec", "tvec", "camera_id", "name", "xys", "point3D_ids"])

CAMERA_MODELS = {
    0: CameraModel(0, "SIMPLE_PINHOLE", 3),
    1: CameraModel(1, "PINHOLE", 4),
    2: CameraModel(2, "SIMPLE_RADIAL", 4),
    3: CameraModel(3, "RADIAL", 5),
    4: CameraModel(4, "OPENCV", 8),
}

def read_cameras_binary(path):
    cameras = {}
    with open(path, "rb") as f:
        num_cameras = struct.unpack("<Q", f.read(8))[0]
        for _ in range(num_cameras):
            props = struct.unpack("<iiQQ", f.read(24))
            camera_id, model_id, width, height = props
            num_params = CAMERA_MODELS[model_id].num_params
            params = struct.unpack("<" + "d" * num_params, f.read(8 * num_params))
            cameras[camera_id] = Camera(camera_id, CAMERA_MODELS[model_id].model_name, width, height, np.array(params))
    return cameras

def read_images_binary(path):
    images = {}
    with open(path, "rb") as f:
        num_images = struct.unpack("<Q", f.read(8))[0]
        for _ in range(num_images):
            props = struct.unpack("<idddddddi", f.read(64))
            image_id = props[0]
            qvec = np.array(props[1:5])
            tvec = np.array(props[5:8])
            camera_id = props[8]
            
            name = ""
            ch = f.read(1)
            while ch != b"\x00":
                name += ch.decode("utf-8")
                ch = f.read(1)
            
            num_points = struct.unpack("<Q", f.read(8))[0]
            xys = np.zeros((num_points, 2))
            point3D_ids = np.zeros(num_points, dtype=np.int64)
            for i in range(num_points):
                xys[i] = struct.unpack("<dd", f.read(16))
                point3D_ids[i] = struct.unpack("<q", f.read(8))[0]
            
            images[image_id] = BaseImage(image_id, qvec, tvec, camera_id, name, xys, point3D_ids)
    return images


# ============ GROUNDING DINO DETECTOR ============

class GroundedSAMDetector:
    def __init__(self, device="cuda", 
                 dino_config="GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py",
                 dino_weights="weights/groundingdino_swint_ogc.pth",
                 sam_weights="weights/sam_vit_h_4b8939.pth"):
        
        self.device = device
        self.grounding_model = None
        self.sam_predictor = None
        
        # Load GroundingDINO
        try:
            from groundingdino.util.inference import load_model
            
            if os.path.exists(dino_weights) and os.path.exists(dino_config):
                self.grounding_model = load_model(dino_config, dino_weights, device=device)
                print("✓ GroundingDINO loaded")
            else:
                print(f"✗ GroundingDINO weights not found: {dino_weights}")
        except ImportError:
            print("✗ GroundingDINO not installed: pip install groundingdino-py")
        
        # Load SAM
        try:
            from segment_anything import sam_model_registry, SamPredictor
            
            if os.path.exists(sam_weights):
                sam = sam_model_registry["vit_h"](checkpoint=sam_weights)
                sam.to(device=device)
                self.sam_predictor = SamPredictor(sam)
                print("✓ SAM loaded")
            else:
                print(f"✗ SAM weights not found: {sam_weights}")
        except ImportError:
            print("✗ SAM not installed: pip install segment-anything")
    
    def detect(self, image_path, text_prompt, box_threshold=0.3, text_threshold=0.25):
        if self.grounding_model is None:
            return []
        
        from groundingdino.util.inference import load_image, predict
        
        image_source, image = load_image(image_path)
        h, w = image_source.shape[:2]
        
        boxes, logits, phrases = predict(
            model=self.grounding_model,
            image=image,
            caption=text_prompt,
            box_threshold=box_threshold,
            text_threshold=text_threshold,
            device=self.device
        )
        
        # Convert to pixel coordinates
        boxes_pixel = boxes.cpu().numpy()
        boxes_pixel[:, [0, 2]] *= w
        boxes_pixel[:, [1, 3]] *= h
        
        detections = []
        
        for box, score, phrase in zip(boxes_pixel, logits.cpu().numpy(), phrases):
            mask = None
            
            if self.sam_predictor is not None:
                self.sam_predictor.set_image(image_source)
                masks, _, _ = self.sam_predictor.predict(box=box, multimask_output=False)
                mask = masks[0]
            
            detections.append({
                "label": phrase,
                "bbox": box.tolist(),
                "mask": mask,
                "score": float(score)
            })
        
        return detections


# ============ SCENE MAP ============

class SceneMap:
    """
    Maintains a 3D map of all objects with their world coordinates
    and associates them with drawers based on geometry
    """
    def __init__(self, scene_graph_path, drawer_plys):
        with open(scene_graph_path, 'r') as f:
            self.scene_graph = json.load(f)
        
        # Load drawer point clouds for geometric association
        self.drawer_clouds = {}
        self.drawer_bboxes = {}
        
        for i, ply_path in enumerate(drawer_plys):
            drawer_id = f"drawer_{i+1}"
            cloud = o3d.io.read_point_cloud(ply_path)
            self.drawer_clouds[drawer_id] = cloud
            self.drawer_bboxes[drawer_id] = cloud.get_axis_aligned_bounding_box()
            
            # Also store from scene graph
            for d in self.scene_graph["drawers"]:
                if d["id"] == drawer_id:
                    d["bbox_min"] = np.asarray(self.drawer_bboxes[drawer_id].min_bound).tolist()
                    d["bbox_max"] = np.asarray(self.drawer_bboxes[drawer_id].max_bound).tolist()
        
        # All detected objects in world coordinates
        self.objects = []
        
        # Map: drawer_id -> list of objects
        self.drawer_contents = {d["id"]: [] for d in self.scene_graph["drawers"]}
    
    def find_drawer_for_point(self, point_3d, distance_threshold=2.0):
        """
        Find which drawer a 3D point belongs to based on geometry
        
        Args:
            point_3d: [x, y, z] world coordinates
            distance_threshold: max distance to associate with a drawer
        
        Returns:
            drawer_id or None
        """
        point = np.array(point_3d)
        
        best_drawer = None
        best_distance = float('inf')
        
        for drawer_id, cloud in self.drawer_clouds.items():
            # Method 1: Check if inside bounding box (expanded)
            bbox = self.drawer_bboxes[drawer_id]
            margin = 0.5
            
            min_b = np.asarray(bbox.min_bound) - margin
            max_b = np.asarray(bbox.max_bound) + margin
            
            if np.all(point >= min_b) and np.all(point <= max_b):
                # Inside expanded bbox, compute distance to centroid
                centroid = np.mean(np.asarray(cloud.points), axis=0)
                dist = np.linalg.norm(point - centroid)
                
                if dist < best_distance:
                    best_distance = dist
                    best_drawer = drawer_id
            else:
                # Method 2: Distance to nearest point in drawer cloud
                cloud_points = np.asarray(cloud.points)
                distances = np.linalg.norm(cloud_points - point, axis=1)
                min_dist = np.min(distances)
                
                if min_dist < best_distance and min_dist < distance_threshold:
                    best_distance = min_dist
                    best_drawer = drawer_id
        
        return best_drawer, best_distance
    
    def add_object(self, label, position_3d, score, source_image=None):
        """
        Add a detected object to the map
        
        Args:
            label: object class name
            position_3d: [x, y, z] world coordinates
            score: detection confidence
            source_image: which image it was detected in
        """
        position = np.array(position_3d)
        
        # Find which drawer this object belongs to
        drawer_id, distance = self.find_drawer_for_point(position)
        
        obj = {
            "label": label,
            "position": position.tolist(),
            "score": score,
            "drawer_id": drawer_id,
            "distance_to_drawer": distance,
            "source_image": source_image
        }
        
        self.objects.append(obj)
        
        if drawer_id is not None:
            self.drawer_contents[drawer_id].append(obj)
        
        return drawer_id
    
    def deduplicate_objects(self, distance_threshold=0.3):
        """Merge duplicate detections of same object"""
        
        # Group by label
        by_label = {}
        for obj in self.objects:
            label = obj["label"]
            if label not in by_label:
                by_label[label] = []
            by_label[label].append(obj)
        
        merged_objects = []
        
        for label, objs in by_label.items():
            if len(objs) == 1:
                merged_objects.append(objs[0])
                continue
            
            # Cluster nearby objects
            used = [False] * len(objs)
            
            for i, obj in enumerate(objs):
                if used[i]:
                    continue
                
                cluster = [obj]
                used[i] = True
                pos_i = np.array(obj["position"])
                
                for j in range(i + 1, len(objs)):
                    if used[j]:
                        continue
                    
                    pos_j = np.array(objs[j]["position"])
                    if np.linalg.norm(pos_i - pos_j) < distance_threshold:
                        cluster.append(objs[j])
                        used[j] = True
                
                # Merge cluster
                avg_pos = np.mean([np.array(o["position"]) for o in cluster], axis=0)
                best_score = max(o["score"] for o in cluster)
                drawer_id = cluster[0]["drawer_id"]  # Use first detection's drawer
                
                merged_objects.append({
                    "label": label,
                    "position": avg_pos.tolist(),
                    "score": best_score,
                    "drawer_id": drawer_id,
                    "detection_count": len(cluster)
                })
        
        self.objects = merged_objects
        
        # Rebuild drawer contents
        self.drawer_contents = {d["id"]: [] for d in self.scene_graph["drawers"]}
        for obj in self.objects:
            if obj["drawer_id"] is not None:
                self.drawer_contents[obj["drawer_id"]].append(obj)
    
    def get_map_summary(self):
        """Get summary of all mapped objects"""
        summary = {
            "total_objects": len(self.objects),
            "drawers": {}
        }
        
        for drawer_id, contents in self.drawer_contents.items():
            summary["drawers"][drawer_id] = {
                "object_count": len(contents),
                "objects": [{"label": o["label"], "score": o["score"]} for o in contents]
            }
        
        return summary
    
    def export_scene_graph(self, output_path):
        """Export updated scene graph with contents"""
        for drawer in self.scene_graph["drawers"]:
            drawer["contents"] = []
            for obj in self.drawer_contents[drawer["id"]]:
                drawer["contents"].append({
                    "label": obj["label"],
                    "position": obj["position"],
                    "score": obj["score"]
                })
        
        with open(output_path, 'w') as f:
            json.dump(self.scene_graph, f, indent=2)
        
        print(f"Scene graph saved to {output_path}")
    
    def visualize(self):
        """Visualize map with objects"""
        geometries = []
        
        # Drawer clouds
        colors = [[1,0,0], [0,1,0], [0,0,1], [1,1,0]]
        for i, (drawer_id, cloud) in enumerate(self.drawer_clouds.items()):
            vis_cloud = o3d.geometry.PointCloud(cloud)
            vis_cloud.paint_uniform_color(colors[i % len(colors)])
            geometries.append(vis_cloud)
        
        # Object markers (spheres at detected positions)
        for obj in self.objects:
            sphere = o3d.geometry.TriangleMesh.create_sphere(radius=0.1)
            sphere.translate(obj["position"])
            sphere.paint_uniform_color([1, 0.5, 0])  # orange
            geometries.append(sphere)
        
        # Coordinate frame
        coord = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.5)
        geometries.append(coord)
        
        o3d.visualization.draw_geometries(geometries, window_name="Scene Map")


# ============ CONTENT MAPPER ============

class DrawerContentMapper:
    def __init__(self, scene_graph_path, drawer_plys, colmap_reconstructions):
        """
        Args:
            scene_graph_path: path to scene_graph.json
            drawer_plys: list of drawer PLY paths
            colmap_reconstructions: list of COLMAP sparse paths (same order as drawer_plys)
        """
        self.scene_map = SceneMap(scene_graph_path, drawer_plys)
        self.colmap_paths = colmap_reconstructions
        self.detector = GroundedSAMDetector()
    
    def get_camera_matrix(self, camera):
        if camera.model == "PINHOLE":
            fx, fy, cx, cy = camera.params
        elif camera.model in ["SIMPLE_PINHOLE", "SIMPLE_RADIAL"]:
            fx = fy = camera.params[0]
            cx, cy = camera.params[1], camera.params[2]
        else:
            fx = fy = camera.params[0]
            cx, cy = camera.width / 2, camera.height / 2
        
        return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
    
    def get_pose_matrix(self, image):
        qvec = image.qvec
        r = R.from_quat([qvec[1], qvec[2], qvec[3], qvec[0]])
        
        T = np.eye(4)
        T[:3, :3] = r.as_matrix()
        T[:3, 3] = image.tvec
        
        return T
    
    def backproject(self, u, v, depth, K, T_wc):
        x = (u - K[0, 2]) * depth / K[0, 0]
        y = (v - K[1, 2]) * depth / K[1, 1]
        
        point_cam = np.array([x, y, depth, 1])
        T_cw = np.linalg.inv(T_wc)
        point_world = T_cw @ point_cam
        
        return point_world[:3]
    
    def estimate_depth(self, colmap_path):
        """Estimate average scene depth from COLMAP points"""
        points_path = os.path.join(colmap_path, "points3D.bin")
        
        if os.path.exists(points_path):
            # Could read points3D.bin for actual depth
            pass
        
        # Default estimate
        return 3.0
    
    def process_reconstruction(self, colmap_path, text_prompt):
        """Process one COLMAP reconstruction"""
        print(f"\nProcessing: {colmap_path}")
        
        cameras_path = os.path.join(colmap_path, "cameras.bin")
        images_path = os.path.join(colmap_path, "images.bin")
        
        if not os.path.exists(cameras_path):
            print(f"  ✗ cameras.bin not found")
            return
        
        cameras = read_cameras_binary(cameras_path)
        images = read_images_binary(images_path)
        
        print(f"  Found {len(images)} images")
        
        # Find images directory
        base_path = os.path.dirname(os.path.dirname(colmap_path))
        images_dir = os.path.join(base_path, "dense", "images")
        if not os.path.exists(images_dir):
            images_dir = os.path.join(base_path, "images")
        
        print(f"  Images dir: {images_dir}")
        
        estimated_depth = self.estimate_depth(colmap_path)
        
        # Process every Nth image
        image_list = list(images.values())
        step = max(1, len(image_list) // 5)  # ~5 images per reconstruction
        
        for img in image_list[::step]:
            img_path = os.path.join(images_dir, img.name)
            
            if not os.path.exists(img_path):
                continue
            
            print(f"  Processing: {img.name}")
            
            detections = self.detector.detect(img_path, text_prompt)
            
            if len(detections) == 0:
                print(f"    No detections")
                continue
            
            camera = cameras[img.camera_id]
            K = self.get_camera_matrix(camera)
            T_wc = self.get_pose_matrix(img)
            
            for det in detections:
                bbox = det["bbox"]
                u = (bbox[0] + bbox[2]) / 2
                v = (bbox[1] + bbox[3]) / 2
                
                point_3d = self.backproject(u, v, estimated_depth, K, T_wc)
                
                # Add to scene map - drawer association happens automatically
                drawer_id = self.scene_map.add_object(
                    label=det["label"],
                    position_3d=point_3d,
                    score=det["score"],
                    source_image=img.name
                )
                
                print(f"    Detected: {det['label']} -> {drawer_id} @ {point_3d}")
    
    def process_all(self, text_prompt="tools, screwdriver, wrench, pliers, tape, wires, parts"):
        """Process all reconstructions"""
        print("=" * 50)
        print("DETECTING DRAWER CONTENTS")
        print("=" * 50)
        
        for colmap_path in self.colmap_paths:
            self.process_reconstruction(colmap_path, text_prompt)
        
        # Deduplicate
        print("\nDeduplicating detections...")
        self.scene_map.deduplicate_objects()
        
        # Summary
        print("\n" + "=" * 50)
        print("MAP SUMMARY")
        print("=" * 50)
        summary = self.scene_map.get_map_summary()
        print(f"Total objects: {summary['total_objects']}")
        for drawer_id, info in summary["drawers"].items():
            print(f"\n{drawer_id}: {info['object_count']} objects")
            for obj in info["objects"]:
                print(f"  - {obj['label']} ({obj['score']:.0%})")
    
    def save(self, output_path="cabinet_map/scene_graph_with_contents.json"):
        self.scene_map.export_scene_graph(output_path)
    
    def visualize(self):
        self.scene_map.visualize()


# ============ QUERY INTERFACE ============

def query(scene_graph_path, question):
    """Natural language queries"""
    with open(scene_graph_path, 'r') as f:
        scene = json.load(f)
    
    q = question.lower()
    
    # Where is X?
    if "where" in q:
        for drawer in scene["drawers"]:
            for obj in drawer.get("contents", []):
                if obj["label"].lower() in q:
                    pos = obj["position"]
                    return f"'{obj['label']}' is in {drawer['id']} at world coordinates [{pos[0]:.2f}, {pos[1]:.2f}, {pos[2]:.2f}]"
        return "Object not found"
    
    # What is in drawer X?
    if "what" in q and "drawer" in q:
        for drawer in scene["drawers"]:
            if drawer["id"] in q or drawer["id"].replace("_", " ") in q:
                contents = drawer.get("contents", [])
                if contents:
                    items = [f"  - {c['label']} at [{c['position'][0]:.2f}, {c['position'][1]:.2f}, {c['position'][2]:.2f}]" for c in contents]
                    return f"{drawer['id']} contains:\n" + "\n".join(items)
                return f"{drawer['id']} is empty"
        return "Drawer not found"
    
    # List all
    if "list" in q or "all" in q:
        lines = []
        for drawer in scene["drawers"]:
            contents = drawer.get("contents", [])
            labels = [c["label"] for c in contents]
            lines.append(f"{drawer['id']}: {', '.join(labels) if labels else 'empty'}")
        return "\n".join(lines)
    
    return "Try: 'Where is screwdriver?', 'What is in drawer_1?', 'List all'"


# ============ MAIN ============

if __name__ == "__main__":
    
    mapper = DrawerContentMapper(
        scene_graph_path="cabinet_map/scene_graph.json",
        drawer_plys=[
            "cabinet_map/drawer_1.ply",
            "cabinet_map/drawer_2.ply",
            "cabinet_map/drawer_3.ply",
        ],
        colmap_reconstructions=[
            "data/1_reconstruction/sparse/0",
            "data/2_reconstruction/sparse/0",
            "data/4_reconstruction/sparse/0",
        ]
    )
    
    # Process all images and detect objects
    mapper.process_all(
        text_prompt="battery, components, connector, cutter, dmm, pen, pen_box, stapler, tweezer, wires"
    )
    
    # Save scene graph with contents
    mapper.save("cabinet_map/scene_graph_with_contents.json")
    
    # Visualize
    mapper.visualize()
    
    # Test queries
    print("\n" + "=" * 50)
    print("QUERY INTERFACE")
    print("=" * 50)
    print(query("cabinet_map/scene_graph_with_contents.json", "List all"))
    print()
    print(query("cabinet_map/scene_graph_with_contents.json", "How many drawers?"))
    print()
    print(query("cabinet_map/scene_graph_with_contents.json", "What is in 1st drawer?"))
    print()
    print(query("cabinet_map/scene_graph_with_contents.json", "Where is stapler?"))