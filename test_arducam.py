
import cv2
import time

# Open Arducam OV9281 USB camera
cap = cv2.VideoCapture(0, cv2.CAP_V4L2)

if not cap.isOpened():
    raise RuntimeError("Could not open Arducam!")

# Request MJPEG for high frame rates
cap.set(
    cv2.CAP_PROP_FOURCC,
    cv2.VideoWriter_fourcc(*"MJPG")
)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_FPS, 100)

print("Camera opened!")
print("Width:", cap.get(cv2.CAP_PROP_FRAME_WIDTH))
print("Height:", cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
print("Requested FPS:", cap.get(cv2.CAP_PROP_FPS))

last_time = time.perf_counter()

while True:
    success, frame = cap.read()

    if not success:
        print("Failed to capture frame")
        break

    now = time.perf_counter()
    fps = 1.0 / max(now - last_time, 1e-6)
    last_time = now

    cv2.putText(
        frame,
        f"Capture FPS: {fps:.1f}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255, 255, 255),
        2
    )

    cv2.imshow("Arducam OV9281 Live Feed", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
