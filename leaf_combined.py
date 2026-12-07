
import cv2
import csv
import math
import numpy as np
from ultralytics import YOLO

# Load our trained YOLO model
model = YOLO("runs/segment/train-7/weights/best.pt")

# Open the video
video = cv2.VideoCapture("flight_19691231_160057.avi")

if not video.isOpened():
    raise RuntimeError("Could not open video")

fps = video.get(cv2.CAP_PROP_FPS)
width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))

if fps <= 0:
    video.release()
    raise RuntimeError("Invalid frame rate")

# Store previous positions for each leaf
previous_positions = {}

with open("leaf_combined.csv", "w", newline="") as file:

    writer = csv.writer(file)

    writer.writerow([
        "Frame",
        "Time (s)",
        "Leaf ID",
        "X (pixels)",
        "Y (pixels)",
        "Displacement (pixels)",
        "Speed (pixels/sec)",
        "Area (pixels^2)"
    ])

    frame_number = 0

    while True:
        success, frame = video.read()

        if not success:
            break

        # Detect and track leaves
        result = model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            conf=0.50,
            verbose=False
        )[0]

        if (
            result.boxes is not None
            and result.boxes.id is not None
            and result.masks is not None
        ):

            leaf_ids = result.boxes.id.int().cpu().tolist()
            centers = result.boxes.xywh.cpu().numpy()
            polygons = result.masks.xy

            for leaf_id, box, polygon in zip(
                leaf_ids, centers, polygons
            ):

                # Leaf center coordinates
                x, y = float(box[0]), float(box[1])

                # Calculate leaf area
                mask = np.zeros(
                    (height, width),
                    dtype=np.uint8
                )

                points = np.round(
                    polygon
                ).astype(np.int32)

                if len(points) < 3:
                    continue

                cv2.fillPoly(mask, [points], 255)

                area = cv2.countNonZero(mask)

                # Calculate leaf movement
                displacement = 0.0
                speed = 0.0

                if leaf_id in previous_positions:

                    old_x, old_y, old_frame = (
                        previous_positions[leaf_id]
                    )

                    displacement = math.hypot(
                        x - old_x,
                        y - old_y
                    )

                    dt = (frame_number - old_frame) / fps

                    if dt > 0:
                        speed = displacement / dt

                previous_positions[leaf_id] = (
                    x, y, frame_number
                )

                # Save measurements
                writer.writerow([
                    frame_number,
                    round(frame_number / fps, 3),
                    leaf_id,
                    round(x, 2),
                    round(y, 2),
                    round(displacement, 2),
                    round(speed, 2),
                    area
                ])

        frame_number += 1

        if frame_number % 30 == 0:
            print(f"Processed {frame_number} frames")

video.release()

print("Analysis complete!")
print("Results saved to leaf_combined.csv")
