
from ultralytics import YOLO

# Load our trained leaf segmentation model
model = YOLO("runs/segment/train-7/weights/best.pt")

# Analyze the recorded drone video
model.predict(
    source="flight_20261206_151019.avi",
    imgsz=640,
    conf=0.35,
    save=True,
    show=False
)

print("YOLO detection complete!")
