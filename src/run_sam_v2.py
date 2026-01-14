import torch
import cv2
import os
from pathlib import Path
import sys
sys.path.append('./sam2')

from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor

checkpoint = "./sam2/checkpoints/sam2.1_hiera_large.pt"
model_cfg = "configs/sam2.1/sam2.1_hiera_l.yaml"

frames_dir = "./colmap_frames"
output_dir = "./sam_masks"
os.makedirs(output_dir, exist_ok=True)

device = "cuda" if torch.cuda.is_available() else "cpu"

# Load SAM2 from local checkpoint
sam = build_sam2(model_cfg, checkpoint, device=device)

predictor = SAM2ImagePredictor(sam)

# Process frames
frames = sorted([f for f in os.listdir(frames_dir) if f.endswith(".jpg")])

for i, frame_file in enumerate(frames):
    img_path = os.path.join(frames_dir, frame_file)
    img = cv2.imread(img_path)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    predictor.set_image(img_rgb)

    masks = predictor.predict(
        point_coords=None,
        point_labels=None,
        box=None,
        multimask_output=True
    )

    for j, m in enumerate(masks[0]):
        mask = (m * 255).astype("uint8")
        cv2.imwrite(
            os.path.join(output_dir, f"{frame_file}_mask_{j}.png"),
            mask
        )

    print(f"[{i+1}/{len(frames)}] Processed {frame_file}")

print("All masks saved in:", output_dir)
