import cv2
import os
import random

video_path = "videos/one-short.mp4"
output_folder = "bat-yolo"
num_frames_to_save = 100

os.makedirs(output_folder, exist_ok=True)

cap = cv2.VideoCapture(video_path)
if not cap.isOpened():
    raise RuntimeError("Could not open video")

total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
if total_frames < num_frames_to_save:
    raise ValueError(f"Video only has {total_frames} frames")

frame_indices = sorted(random.sample(range(total_frames), num_frames_to_save))

for i, frame_idx in enumerate(frame_indices, start=1):
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)

    success, frame = cap.read()
    if not success:
        print(f"Could not read frame {frame_idx}")
        continue

    output_path = os.path.join(output_folder, f"{i:03d}.jpg")
    cv2.imwrite(output_path, frame)

cap.release()

print(f"Saved {num_frames_to_save} frames to {output_folder}")
