
import cv2
import time
import torch
from ultralytics import YOLO

# Our trained leaf segmentation model
model = YOLO("best.pt")

# Use GPU if available
device = 0 if torch.cuda.is_available() else "cpu"

print("Using device:", device)

cap = cv2.VideoCapture(0, cv2.CAP_V4L2)

if not cap.isOpened():
    raise RuntimeError("Camera not found!")

cap.set(
    cv2.CAP_PROP_FOURCC,
    cv2.VideoWriter_fourcc(*"MJPG")
)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_FPS, 100)

previous_time = time.perf_counter()

while True:
    success, frame = cap.read()

    if not success:
        print("Failed to read frame")
        break

    # Run trained model on camera frame
    results = model.predict(
        source=frame,
        device=device,
        imgsz=320,
        conf=0.35,
        verbose=False
    )

    # Draw detected leaves
    annotated = results[0].plot()

    current_time = time.perf_counter()

    fps = 1.0 / max(
        current_time - previous_time,
        1e-6
    )

    previous_time = current_time

    cv2.putText(
        annotated,
        f"Processing FPS: {fps:.1f}",
        (15, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    cv2.imshow("Jetson YOLO Leaf Detection", annotated)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
