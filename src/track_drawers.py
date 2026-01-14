import os
import cv2
import torch
import numpy as np
import random
import json
import sys

sys.path.append('./sam2')
from sam2.build_sam import build_sam2_video_predictor

# --- CONFIGURATION ---
VIDEO_PATH = "toolchest_5_hd.mp4"
OUTPUT_VIDEO = "tracked_drawers_refined.mp4"
DATA_OUTPUT_DIR = "tracking_data"
CHECKPOINT = "./sam2/checkpoints/sam2.1_hiera_large.pt"
CONFIG = "configs/sam2.1/sam2.1_hiera_l.yaml"
FRAME_DIR = "./temp_frames"
STRIDE = 10 
PROMPT_FRAME_INDICES = [0, 15, 30, 45, 60] # Adjust these based on when drawers open!
DISPLAY_SCALE = 0.25 

# --- COLORS ---
def get_color(obj_id):
    random.seed(obj_id)
    return (random.randint(50, 255), random.randint(50, 255), random.randint(50, 255))

# --- HELPER: EXTRACT FRAMES ---
def extract_frames(video_path, output_dir, stride=10):
    if not os.path.exists(output_dir): os.makedirs(output_dir)
    for f in os.listdir(output_dir): os.remove(os.path.join(output_dir, f))
    cap = cv2.VideoCapture(video_path)
    count = 0
    saved_count = 0
    print(f"Extracting frames (keeping every {stride}th frame)...")
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
        if count % stride == 0:
            cv2.imwrite(os.path.join(output_dir, f"{saved_count:05d}.jpg"), frame)
            saved_count += 1
        count += 1
    cap.release()
    print(f"Saved {saved_count} frames.")
    return sorted([os.path.join(output_dir, f) for f in os.listdir(output_dir) if f.endswith('.jpg')])

# --- INTERACTIVE STATE ---
# New Structure: { frame_idx: { obj_id: { "points": [], "labels": [] } } }
all_prompts = {} 

current_frame_idx = 0
current_obj_id = 1
# Temp lists for the current object being edited
current_points = [] 
current_labels = [] 

def select_point(event, x, y, flags, param):
    global current_points, current_labels, current_obj_id
    
    display_image = param['display']
    
    # SCALE UP: Convert click (UI space) to Real (4K space)
    real_x = int(x / DISPLAY_SCALE)
    real_y = int(y / DISPLAY_SCALE)
    
    if event == cv2.EVENT_LBUTTONDOWN:
        # POSITIVE CLICK (Left)
        current_points.append([real_x, real_y])
        current_labels.append(1) # 1 = Positive
        
        # Draw GREEN dot
        cv2.circle(display_image, (x, y), 6, (0, 255, 0), -1)
        cv2.imshow("Multi-Frame Selector", display_image)
        print(f"   [ID {current_obj_id}] Added POSITIVE point at {real_x},{real_y}")

    elif event == cv2.EVENT_RBUTTONDOWN:
        # NEGATIVE CLICK (Right)
        current_points.append([real_x, real_y])
        current_labels.append(0) # 0 = Negative
        
        # Draw RED dot
        cv2.circle(display_image, (x, y), 6, (0, 0, 255), -1)
        cv2.imshow("Multi-Frame Selector", display_image)
        print(f"   [ID {current_obj_id}] Added NEGATIVE point at {real_x},{real_y}")

def main():
    global current_obj_id, current_points, current_labels, all_prompts, current_frame_idx
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    predictor = build_sam2_video_predictor(CONFIG, CHECKPOINT, device=device)

    frame_paths = extract_frames(VIDEO_PATH, FRAME_DIR, stride=STRIDE)
    
    if not os.path.exists(DATA_OUTPUT_DIR): os.makedirs(DATA_OUTPUT_DIR)
    mask_output_dir = os.path.join(DATA_OUTPUT_DIR, "masks")
    if not os.path.exists(mask_output_dir): os.makedirs(mask_output_dir)

    inference_state = predictor.init_state(video_path=FRAME_DIR, async_loading_frames=True, offload_video_to_cpu=True)

    cv2.namedWindow("Multi-Frame Selector")

    # --- INTERACTION LOOP ---
    valid_prompt_frames = [f for f in PROMPT_FRAME_INDICES if f < len(frame_paths)]
    
    for f_idx in valid_prompt_frames:
        current_frame_idx = f_idx
        current_obj_id = 1 
        current_points = []
        current_labels = []
        
        raw_frame = cv2.imread(frame_paths[f_idx])
        h, w = raw_frame.shape[:2]
        new_w, new_h = int(w * DISPLAY_SCALE), int(h * DISPLAY_SCALE)
        display_frame = cv2.resize(raw_frame, (new_w, new_h))
        
        cv2.putText(display_frame, f"FRAME: {f_idx}", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.setMouseCallback("Multi-Frame Selector", select_point, {'display': display_frame})
        
        print(f"\n>>> ANNOTATING FRAME {f_idx} <<<")
        print("   - Left Click:  Included (Green)")
        print("   - Right Click: Excluded (Red)")
        print("   - 'n': Save Object & Next ID")
        print("   - 'f': Finish Frame & Next Frame")
        
        while True:
            cv2.imshow("Multi-Frame Selector", display_frame)
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('n'): # Next Object
                if len(current_points) > 0:
                    if f_idx not in all_prompts: all_prompts[f_idx] = {}
                    
                    # Store both points and labels
                    all_prompts[f_idx][current_obj_id] = {
                        "points": np.array(current_points, dtype=np.float32),
                        "labels": np.array(current_labels, dtype=np.int32)
                    }
                    
                    print(f"   Saved ID {current_obj_id} ({len(current_points)} clicks). Next ID...")
                    current_obj_id += 1
                    current_points = []
                    current_labels = []
                else:
                    print("   ! Click points first.")

            elif key == ord('f'): # Finish Frame
                if len(current_points) > 0:
                    if f_idx not in all_prompts: all_prompts[f_idx] = {}
                    all_prompts[f_idx][current_obj_id] = {
                        "points": np.array(current_points, dtype=np.float32),
                        "labels": np.array(current_labels, dtype=np.int32)
                    }
                    print(f"   Saved ID {current_obj_id}.")
                break 

    cv2.destroyAllWindows()
    
    # --- SAVE PROMPTS (JSON) ---
    # Need complex conversion because numpy arrays and nested dicts
    json_prompts = {}
    for f_idx, frame_data in all_prompts.items():
        json_prompts[f_idx] = {}
        for oid, data in frame_data.items():
            json_prompts[f_idx][str(oid)] = {
                "points": data["points"].tolist(),
                "labels": data["labels"].tolist()
            }
            
    with open(os.path.join(DATA_OUTPUT_DIR, "prompts.json"), 'w') as f:
        json.dump(json_prompts, f, indent=4)


    # --- REGISTER & PROPAGATE ---
    print("\nRegistering prompts with SAM 2...")
    for f_idx, frame_data in all_prompts.items():
        print(f" -> Processing Frame {f_idx}...")
        for obj_id, data in frame_data.items():
            
            predictor.add_new_points(
                inference_state=inference_state,
                frame_idx=f_idx,
                obj_id=obj_id,
                points=data["points"],
                labels=data["labels"], # Now passing the mix of 0s and 1s
            )

    print("Propagating...")
    tmp = cv2.imread(frame_paths[0])
    height, width, _ = tmp.shape
    out_video = cv2.VideoWriter(OUTPUT_VIDEO, cv2.VideoWriter_fourcc(*'mp4v'), 30.0, (width, height))
    tracking_metadata = {}

    for out_frame_idx, out_obj_ids, out_mask_logits in predictor.propagate_in_video(inference_state):
        current_frame = cv2.imread(frame_paths[out_frame_idx])
        frame_masks = {}
        frame_metadata = {}

        for i, obj_id in enumerate(out_obj_ids):
            mask = (out_mask_logits[i] > 0.0).cpu().numpy().squeeze()
            if mask.max() > 0:
                color = get_color(obj_id)
                colored_mask = np.zeros_like(current_frame)
                colored_mask[:] = color 
                alpha = 0.5
                mask_indices = mask > 0
                current_frame[mask_indices] = cv2.addWeighted(current_frame[mask_indices], 1-alpha, colored_mask[mask_indices], alpha, 0)
                
                y_indices, x_indices = np.where(mask)
                if len(x_indices) > 0:
                    cx, cy = int(np.mean(x_indices)), int(np.mean(y_indices))
                    x_min, x_max = int(np.min(x_indices)), int(np.max(x_indices))
                    y_min, y_max = int(np.min(y_indices)), int(np.max(y_indices))
                    
                    frame_masks[str(obj_id)] = mask
                    frame_metadata[str(obj_id)] = {"bbox": [x_min, y_min, x_max, y_max], "centroid": [cx, cy]}
                    cv2.putText(current_frame, str(obj_id), (cx, cy), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255,255,255), 4)

        mask_filename = os.path.join(mask_output_dir, f"{out_frame_idx:05d}.npz")
        np.savez_compressed(mask_filename, **frame_masks)
        tracking_metadata[out_frame_idx] = frame_metadata
        out_video.write(current_frame)
        if out_frame_idx % 10 == 0: print(f"Rendered {out_frame_idx}")

    out_video.release()
    with open(os.path.join(DATA_OUTPUT_DIR, "metadata.json"), 'w') as f:
        json.dump(tracking_metadata, f, indent=4)
        
    print(f"Finished! Video: {OUTPUT_VIDEO}")

if __name__ == "__main__":
    main()