
from ultralytics import YOLO

# Load our custom-trained leaf model
model = YOLO("runs/segment/train-7/weights/best.pt")

# Run leaf detection on our video
results = model.predict(
    source="leaves_video.mp4",
    save=True,
    conf=0.25,
    stream=True
)

# Process each frame
for result in results:
    print(f"Leaves detected: {len(result.boxes)}")

print("Video detection complete!")
