import cv2
import os

# --- CONFIGURATION ---
VIDEO_PATH = 'multi_motion_cabinet.mp4'   # <--- Put your video path here
OUTPUT_DIR = 'cabinet_dataset_fixed'
FRAME_RATE = 2  # Extract 2 frames per second

# ROTATION SETTINGS
ROTATE_VIDEO = True
# Options: 
# cv2.ROTATE_90_CLOCKWISE (Try this first)
# cv2.ROTATE_90_COUNTERCLOCKWISE (If it ends up upside down)
ROTATION_CODE = cv2.ROTATE_90_CLOCKWISE 
# ---------------------

def extract_and_rotate_frames():
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)

    cap = cv2.VideoCapture(VIDEO_PATH)
    
    if not cap.isOpened():
        print("Error: Could not open video.")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    # Handle cases where FPS is 0 or unreadable
    if fps == 0: fps = 30 
    
    frame_interval = int(fps / FRAME_RATE)
    if frame_interval < 1: frame_interval = 1
    
    count = 0
    saved_count = 0

    print(f"Processing... Outputting to '{OUTPUT_DIR}'")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if count % frame_interval == 0:
            # --- ROTATION LOGIC ---
            if ROTATE_VIDEO:
                try:
                    frame = cv2.rotate(frame, ROTATION_CODE)
                except Exception as e:
                    print(f"Rotation failed: {e}")
            # ----------------------

            frame_name = os.path.join(OUTPUT_DIR, f"frame_{saved_count:05d}.jpg")
            cv2.imwrite(frame_name, frame)
            saved_count += 1
        
        count += 1

    cap.release()
    print(f"Done! Saved {saved_count} upright images.")

if __name__ == "__main__":
    extract_and_rotate_frames()