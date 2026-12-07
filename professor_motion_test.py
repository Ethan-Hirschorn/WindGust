
import cv2
import csv
import numpy as np

# Professor's vegetation video
video_path = "flight_20261206_151019.avi"

cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    raise RuntimeError("Could not open video")

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

if fps <= 0:
    raise RuntimeError("Invalid frame rate")

# Save video with optical flow arrows
fourcc = cv2.VideoWriter_fourcc(*"mp4v")

out = cv2.VideoWriter(
    "professor_motion_output.mp4",
    fourcc,
    fps,
    (width, height)
)

if not out.isOpened():
    cap.release()
    raise RuntimeError("Could not create output video")

success, previous_frame = cap.read()

if not success:
    cap.release()
    out.release()
    raise RuntimeError("Could not read first frame")

previous_gray = cv2.cvtColor(
    previous_frame, cv2.COLOR_BGR2GRAY
)

# Store velocity components from each frame
velocities_x = []
velocities_y = []

# Store rows so RMS can be calculated afterward
data_rows = []

frame_number = 1

while True:
    success, frame = cap.read()

    if not success:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Calculate optical flow
    flow = cv2.calcOpticalFlowFarneback(
        previous_gray,
        gray,
        None,
        0.5,
        3,
        15,
        3,
        5,
        1.2,
        0
    )

    # Convert pixel displacement to pixel velocity
    vx = flow[..., 0] * fps
    vy = flow[..., 1] * fps

    # Calculate average velocity components
    mean_vx = float(np.mean(vx))
    mean_vy = float(np.mean(vy))

    # Calculate average magnitude of velocity
    magnitude = np.sqrt(vx**2 + vy**2)
    mean_speed = float(np.mean(magnitude))

    velocities_x.append(mean_vx)
    velocities_y.append(mean_vy)

    data_rows.append([
        frame_number,
        round(frame_number / fps, 3),
        mean_vx,
        mean_vy,
        mean_speed
    ])

    # Draw arrows on video
    display = frame.copy()
    step = 20

    for y in range(step // 2, height, step):
        for x in range(step // 2, width, step):

            dx = flow[y, x, 0]
            dy = flow[y, x, 1]

            if np.hypot(dx, dy) < 0.15:
                continue

            cv2.arrowedLine(
                display,
                (x, y),
                (int(x + dx * 5), int(y + dy * 5)),
                (0, 255, 0),
                1,
                tipLength=0.3
            )

    out.write(display)
    previous_gray = gray
    frame_number += 1

    if frame_number % 100 == 0:
        print(f"Processed {frame_number} frames")

cap.release()
out.release()

# Calculate RMS fluctuations across frame-mean velocities
vx_array = np.array(velocities_x)
vy_array = np.array(velocities_y)

if len(vx_array) == 0:
    raise RuntimeError("No motion measurements collected")

vx_mean = np.mean(vx_array)
vy_mean = np.mean(vy_array)

vx_fluct = vx_array - vx_mean
vy_fluct = vy_array - vy_mean

rms_velocity = np.sqrt(
    np.mean(vx_fluct**2 + vy_fluct**2)
)

# Export CSV
with open("professor_motion_rms.csv", "w", newline="") as file:
    writer = csv.writer(file)

    writer.writerow([
        "Frame",
        "Time (s)",
        "Mean Vx (pixels/sec)",
        "Mean Vy (pixels/sec)",
        "Mean Speed (pixels/sec)",
        "RMS Fluctuation (pixels/sec)"
    ])

    for row, dx, dy in zip(
        data_rows, vx_fluct, vy_fluct
    ):
        fluctuation_magnitude = np.sqrt(dx**2 + dy**2)

        writer.writerow([
            *row,
            round(float(fluctuation_magnitude), 3)
        ])

print("Optical flow analysis complete!")
print("Saved professor_motion_output.mp4")
print("Saved professor_motion_rms.csv")
print(f"Overall RMS velocity: {rms_velocity:.2f} pixels/sec")
