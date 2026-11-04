
from ultralytics import YOLO

# Load our trained leaf segmentation model
model = YOLO("runs/segment/train-7/weights/best.pt")

# Track individual leaves throughout the video
results = model.track(
    source="leaves_video.mp4",
    tracker="bytetrack.yaml",
    conf=0.25,
    persist=True,
    save=True,
    stream=True
)

# Print tracking information for each frame
for frame_num, result in enumerate(results):
    if result.boxes is None or result.boxes.id is None:
        print(f"Frame {frame_num}: No tracked leaves")
        continue

    leaf_ids = result.boxes.id.int().cpu().tolist()

    print(f"Frame {frame_num}: Tracking {len(leaf_ids)} leaves")
    print(f"Leaf IDs: {leaf_ids}")

print("Leaf tracking complete!")
