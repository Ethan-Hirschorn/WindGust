
import cv2
import csv
import time
from pathlib import Path
from datetime import datetime

# Camera settings
CAMERA_ID = 0
WIDTH = 640
HEIGHT = 480
FPS = 30

# Create a folder for flight recordings
folder = Path("flight_data")
folder.mkdir(exist_ok=True)

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

video_path = folder / f"flight_{timestamp}.avi"
csv_path = folder / f"timestamps_{timestamp}.csv"

# Open the Arducam OV9281
cap = cv2.VideoCapture(CAMERA_ID, cv2.CAP_V4L2)

if not cap.isOpened():
    raise RuntimeError("Could not open Arducam!")

cap.set(
    cv2.CAP_PROP_FOURCC,
    cv2.VideoWriter_fourcc(*"MJPG")
)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
cap.set(cv2.CAP_PROP_FPS, FPS)

# Read actual capture dimensions
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

fourcc = cv2.VideoWriter_fourcc(*"MJPG")

writer = cv2.VideoWriter(
    str(video_path),
    fourcc,
    FPS,
    (width, height)
)

if not writer.isOpened():
    cap.release()
    raise RuntimeError("Could not create video file")

print("Arducam recording started!")
print("Video:", video_path)
print("Timestamps:", csv_path)
print("Press Ctrl+C to stop.")

frame_number = 0
start = time.monotonic()

try:
    with open(csv_path, "w", newline="") as file:
        csv_writer = csv.writer(file)
        csv_writer.writerow([
            "Frame",
            "Elapsed Time (s)"
        ])

        while True:
            success, frame = cap.read()

            if not success:
                print("Camera frame failed")
                break

            elapsed = time.monotonic() - start

            # Ensure 3-channel video output
            if len(frame.shape) == 2:
                frame = cv2.cvtColor(
                    frame,
                    cv2.COLOR_GRAY2BGR
                )

            writer.write(frame)

            csv_writer.writerow([
                frame_number,
                round(elapsed, 6)
            ])

            frame_number += 1

            if frame_number % 100 == 0:
                print(
                    f"Recorded {frame_number} frames"
                )
                file.flush()

except KeyboardInterrupt:
    print("\nRecording stopped.")

finally:
    cap.release()
    writer.release()

    duration = time.monotonic() - start

    print("Recording saved!")
    print("Frames:", frame_number)
    print("Duration:", round(duration, 2), "s")
    print(
        "Average recording FPS:",
        round(frame_number / max(duration, 0.001), 2)
    )
