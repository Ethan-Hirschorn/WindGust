
from ultralytics import YOLO

# Load our trained leaf segmentation model
model = YOLO("runs/segment/train-7/weights/best.pt")

# Run leaf tracking on professor's video
results = model.track(
    source="leaves_video.mp4",
    tracker="bytetrack.yaml",
    conf=0.10,
    persist=True,
    stream=True,
    save=True
)

for frame_number, result in enumerate(results):

    if result.boxes is None or result.boxes.id is None:
        print(f"Frame {frame_number}: No tracked leaves")
        continue

    leaf_ids = result.boxes.id.int().cpu().tolist()

    print(
        f"Frame {frame_number}: "
        f"Tracking {len(leaf_ids)} leaves"
    )

print("Professor video tracking complete!")
