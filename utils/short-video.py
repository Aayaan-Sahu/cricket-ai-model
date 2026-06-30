import cv2
import os

video_path = "videos/three.mov"
output_path = "videos/three-short.mp4"

beginning_seconds = 19
end_seconds = 24

cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    raise RuntimeError("Could not open video")

fps = cap.get(cv2.CAP_PROP_FPS)
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
duration = total_frames / fps

if beginning_seconds < 0:
    raise ValueError("Beginning time cannot be negative")

if end_seconds > duration:
    raise ValueError(f"End time is past video duration: {duration:.2f} seconds")

if beginning_seconds >= end_seconds:
    raise ValueError("Beginning time must be less than end time")

start_frame = int(beginning_seconds * fps)
end_frame = int(end_seconds * fps)

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

current_frame = start_frame

while current_frame < end_frame:
    success, frame = cap.read()

    if not success:
        break

    out.write(frame)
    current_frame += 1

cap.release()
out.release()

print(f"Saved trimmed video to {output_path}")
