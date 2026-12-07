
import cv2
import csv
import numpy as np

# Professor's original video
video_path = "flight_19691231_160100.avi"

cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    raise RuntimeError("Could not open video. Check the filename.")

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

if fps <= 0:
    raise RuntimeError("Invalid video frame rate")

# Divide the video into a 4x4 grid
rows = 4
cols = 4

# Output video
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter(
    "professor_regions_output.mp4",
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
    raise RuntimeError("Could not read video")

previous_gray = cv2.cvtColor(
    previous_frame, cv2.COLOR_BGR2GRAY
)

# Store regional velocity measurements
region_data = {}
for region_id in range(1, rows * cols + 1):
    region_data[region_id] = []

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

    # Convert to pixels per second
    vx = flow[..., 0] * fps
    vy = flow[..., 1] * fps

    display = frame.copy()
    region_id = 1

    for r in range(rows):
        for c in range(cols):

            x1 = c * width // cols
            x2 = (c + 1) * width // cols
            y1 = r * height // rows
            y2 = (r + 1) * height // rows

            # Motion inside this region
            region_vx = vx[y1:y2, x1:x2]
            region_vy = vy[y1:y2, x1:x2]

            mean_vx = float(np.mean(region_vx))
            mean_vy = float(np.mean(region_vy))

            magnitude = np.hypot(region_vx, region_vy)
            mean_speed = float(np.mean(magnitude))

            # Save this frame's measurements
            region_data[region_id].append([
                frame_number,
                frame_number / fps,
                mean_vx,
                mean_vy,
                mean_speed
            ])

            # Draw grid boundaries
            cv2.rectangle(
                display,
                (x1, y1),
                (x2 - 1, y2 - 1),
                (255, 255, 255),
                1
            )

            # Draw region ID
            cv2.putText(
                display,
                str(region_id),
                (x1 + 5, y1 + 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (255, 255, 255),
                1
            )

            # Draw average motion arrow
            center_x = (x1 + x2) // 2
            center_y = (y1 + y2) // 2

            # Convert velocity back to pixels/frame,
            # then magnify by 5 for visibility
            dx = mean_vx / fps * 5
            dy = mean_vy / fps * 5

            # Limit display arrow length
            length = np.hypot(dx, dy)
            if length > 25:
                dx *= 25 / length
                dy *= 25 / length

            if length > 0.5:
                cv2.arrowedLine(
                    display,
                    (center_x, center_y),
                    (
                        int(center_x + dx),
                        int(center_y + dy)
                    ),
                    (0, 255, 0),
                    2,
                    tipLength=0.3
                )

            region_id += 1

    out.write(display)
    previous_gray = gray

    if frame_number % 100 == 0:
        print(f"Processed {frame_number} frames")

    frame_number += 1

cap.release()
out.release()

# Export regional measurements
with open("professor_regions.csv", "w", newline="") as file:
    writer = csv.writer(file)

    writer.writerow([
        "Region",
        "Frame",
        "Time (s)",
        "Mean Vx (pixels/sec)",
        "Mean Vy (pixels/sec)",
        "Mean Speed (pixels/sec)"
    ])

    for region_id, measurements in region_data.items():
        for row in measurements:
            writer.writerow([region_id] + [
                round(float(value), 3) for value in row
            ])

# Calculate RMS fluctuations for every region
with open("professor_regions_rms.csv", "w", newline="") as file:
    writer = csv.writer(file)

    writer.writerow([
        "Region",
        "RMS Vx (pixels/sec)",
        "RMS Vy (pixels/sec)",
        "Total RMS (pixels/sec)"
    ])

    for region_id, measurements in region_data.items():

        data = np.array(measurements)

        mean_vx_series = data[:, 2]
        mean_vy_series = data[:, 3]

        # Subtract each region's time-average velocity
        vx_fluct = mean_vx_series - np.mean(mean_vx_series)
        vy_fluct = mean_vy_series - np.mean(mean_vy_series)

        rms_vx = np.sqrt(np.mean(vx_fluct ** 2))
        rms_vy = np.sqrt(np.mean(vy_fluct ** 2))

        total_rms = np.sqrt(rms_vx**2 + rms_vy**2)

        writer.writerow([
            region_id,
            round(float(rms_vx), 3),
            round(float(rms_vy), 3),
            round(float(total_rms), 3)
        ])

print("Regional optical flow analysis complete!")
print("Saved professor_regions_output.mp4")
print("Saved professor_regions.csv")
print("Saved professor_regions_rms.csv")
