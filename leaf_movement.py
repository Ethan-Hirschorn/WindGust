
import cv2
import csv
import math
from ultralytics import YOLO

# Load our trained leaf segmentation model
model = YOLO("runs/segment/train-7/weights/best.pt")

# Open the video to obtain its frame rate
video = cv2.VideoCapture("leaves_video.mp4")

fps = video.get(cv2.CAP_PROP_FPS)
video.release()

if fps <= 0:
    raise ValueError("Could not read video frame rate.")

# Store the previous position of each leaf
previous_positions = {}

# Run YOLO tracking
results = model.track(
    source="leaves_video.mp4",
    tracker="bytetrack.yaml",
    conf=0.25,
    persist=True,
    stream=True
)

# Save measurements to a CSV file
with open("leaf_movement.csv", "w", newline="") as file:

    writer = csv.writer(file)

    writer.writerow([
        "Frame",
        "Time (s)",
        "Leaf ID",
        "X (pixels)",
        "Y (pixels)",
        "Displacement (pixels)",
        "Speed (pixels/sec)"
    ])

    for frame_number, result in enumerate(results):

        # Skip frames without tracked leaves
        if result.boxes is None or result.boxes.id is None:
            continue

        leaf_ids = result.boxes.id.int().cpu().tolist()
        centers = result.boxes.xywh.cpu().numpy()

        for leaf_id, box in zip(leaf_ids, centers):

            x, y = box[0], box[1]

            displacement = 0
            speed = 0

            if leaf_id in previous_positions:

                old_x, old_y, old_frame = previous_positions[leaf_id]

                # Calculate movement in pixels
                displacement = math.sqrt(
                    (x - old_x)**2 + (y - old_y)**2
                )

                # Calculate elapsed time
                dt = (frame_number - old_frame) / fps

                if dt > 0:
                    speed = displacement / dt

            # Store current position
            previous_positions[leaf_id] = (x, y, frame_number)

            writer.writerow([
                frame_number,
                round(frame_number / fps, 3),
                leaf_id,
                round(float(x), 2),
                round(float(y), 2),
                round(displacement, 2),
                round(speed, 2)
            ])

print("Leaf movement analysis complete!")
print("Results saved to leaf_movement.csv")
