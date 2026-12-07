
import cv2
from ultralytics import YOLO

# Load our trained YOLO segmentation model
model = YOLO("runs/segment/train-7/weights/best.pt")

# Open the computer's webcam
camera = cv2.VideoCapture(0)

if not camera.isOpened():
    raise RuntimeError("Could not open camera")

print("Live leaf tracking started!")
print("Press Q to stop.")

while True:
    success, frame = camera.read()

    if not success:
        print("Could not read camera frame")
        break

    # Detect and track leaves in live video
    result = model.track(
        frame,
        persist=True,
        tracker="bytetrack.yaml",
        conf=0.25,
        imgsz=640,
        verbose=False
    )[0]

    # Draw detected leaves and tracking IDs
    annotated_frame = result.plot()

    # Display live video
    cv2.imshow("Live YOLO Leaf Tracking", annotated_frame)

    # Press Q to exit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()

print("Live tracking stopped.")
