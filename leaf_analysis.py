
import cv2
import csv
import numpy as np
from ultralytics import YOLO

# Load our trained YOLO leaf segmentation model
model = YOLO("runs/segment/train-7/weights/best.pt")

# Open the video
video = cv2.VideoCapture("leaves_video.mp4")

if not video.isOpened():
    raise RuntimeError("Could not open leaves_video.mp4")

fps = video.get(cv2.CAP_PROP_FPS)
width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))

if fps <= 0:
    video.release()
    raise RuntimeError("Invalid video frame rate")

# Create output video with a black background
fourcc = cv2.VideoWriter_fourcc(*"mp4v")

output = cv2.VideoWriter(
    "leaves_only.mp4",
    fourcc,
    fps,
    (width, height)
)

if not output.isOpened():
    video.release()
    raise RuntimeError("Could not create output video")

# Create CSV file for leaf area measurements
with open("leaf_areas.csv", "w", newline="") as file:

    writer = csv.writer(file)

    writer.writerow([
        "Frame",
        "Time (s)",
        "Leaf ID",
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
            tracker="bytetrack.yaml",
            persist=True,
            conf=0.50,
            verbose=False
        )[0]

        # Start with an entirely black frame
        leaves_only = np.zeros_like(frame)

        # Check whether leaves were segmented
        if result.masks is not None:

            # Get the unique leaf tracking IDs
            ids = (
                result.boxes.id.int().cpu().tolist()
                if result.boxes.id is not None
                else None
            )

            # Process each leaf's segmentation outline
            for i, polygon in enumerate(result.masks.xy):

                polygon = np.round(polygon).astype(np.int32)

                if len(polygon) < 3:
                    continue

                # Create a mask for this leaf
                mask = np.zeros(
                    (height, width),
                    dtype=np.uint8
                )

                cv2.fillPoly(mask, [polygon], 255)

                # Calculate visible leaf area
                area = cv2.countNonZero(mask)

                # Keep leaf pixels; remove the background
                leaves_only[mask > 0] = frame[mask > 0]

                # Save area using its tracking ID
                if ids is not None and i < len(ids):

                    leaf_id = ids[i]

                    writer.writerow([
                        frame_number,
                        round(frame_number / fps, 3),
                        leaf_id,
                        area
                    ])

        # Save the processed frame
        output.write(leaves_only)

        frame_number += 1

        if frame_number % 30 == 0:
            print(f"Processed {frame_number} frames")

video.release()
output.release()

print("Leaf analysis complete!")
print("Saved leaves_only.mp4")
print("Saved leaf_areas.csv")
