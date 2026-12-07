
import cv2
import csv
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

VIDEO = "V04_R1_F85_P1_Wind_08.73ms.mp4"

cap = cv2.VideoCapture(VIDEO)

if not cap.isOpened():
    raise RuntimeError("Could not open the video")

fps = cap.get(cv2.CAP_PROP_FPS)

if fps <= 0:
    raise RuntimeError("Invalid video FPS")

success, previous_frame = cap.read()

if not success:
    raise RuntimeError("Could not read first frame")

# Choose a stationary-looking reference area
print("Select an area that should NOT move.")
print("Press ENTER to confirm, or C to cancel.")

x, y, w, h = cv2.selectROI(
    "Select stationary reference",
    previous_frame,
    fromCenter=False,
    showCrosshair=True
)

cv2.destroyAllWindows()

if w == 0 or h == 0:
    cap.release()
    raise RuntimeError("No reference area selected")

x, y, w, h = map(int, (x, y, w, h))

previous_gray = cv2.cvtColor(
    previous_frame, cv2.COLOR_BGR2GRAY
)

measurements = []
frame_number = 1

while True:
    success, frame = cap.read()

    if not success:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Optical flow across the whole image
    flow = cv2.calcOpticalFlowFarneback(
        previous_gray, gray, None,
        0.5, 3, 15, 3, 5, 1.2, 0
    )

    # Analyze only the selected reference
    region_flow = flow[y:y+h, x:x+w]

    vx = float(np.mean(region_flow[..., 0]) * fps)
    vy = float(np.mean(region_flow[..., 1]) * fps)

    # Magnitude of mean motion vector
    speed = float(np.hypot(vx, vy))

    measurements.append([
        frame_number,
        frame_number / fps,
        vx,
        vy,
        speed
    ])

    previous_gray = gray
    frame_number += 1

    if frame_number % 200 == 0:
        print(f"Processed {frame_number} frames")

cap.release()

# Save frame-by-frame measurements
columns = [
    "Frame",
    "Time (s)",
    "Reference Vx (pixels/sec)",
    "Reference Vy (pixels/sec)",
    "Reference Speed (pixels/sec)"
]

df = pd.DataFrame(measurements, columns=columns)

if df.empty:
    raise RuntimeError("No motion data collected")

df.to_csv("professor_stability.csv", index=False)

# Load existing vegetation measurements
vegetation = pd.read_csv("professor_regions.csv")

# Compare reference motion to regions 5, 6 and 12
selected = [5, 6, 12]

reference = df.rename(columns={
    "Reference Vx (pixels/sec)": "Ref Vx",
    "Reference Vy (pixels/sec)": "Ref Vy"
})

plt.figure(figsize=(11, 6))

# Group motion into 1-second windows
reference["Window"] = np.floor(
    reference["Time (s)"]
).astype(int)

ref_windows = reference.groupby("Window")[
    ["Ref Vx", "Ref Vy"]
].mean()

ref_speed = np.hypot(
    ref_windows["Ref Vx"],
    ref_windows["Ref Vy"]
)

plt.plot(
    ref_windows.index + 0.5,
    ref_speed,
    color="black",
    linewidth=2,
    label="Reference area"
)

vegetation["Window"] = np.floor(
    vegetation["Time (s)"]
).astype(int)

for region in selected:
    data = vegetation[vegetation["Region"] == region]

    windows = data.groupby("Window")[
        ["Mean Vx (pixels/sec)",
         "Mean Vy (pixels/sec)"]
    ].mean()

    speed = np.hypot(
        windows.iloc[:, 0],
        windows.iloc[:, 1]
    )

    plt.plot(
        windows.index + 0.5,
        speed,
        label=f"Region {region}"
    )

plt.xlabel("Time (seconds)")
plt.ylabel("Magnitude of Mean Motion (pixels/sec)")
plt.title("Reference vs. Vegetation Motion")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(
    "professor_stability_graph.png",
    dpi=150
)

plt.show()

print("Stability test complete!")
print("Saved professor_stability.csv")
print("Saved professor_stability_graph.png")
print(
    "Mean reference motion:",
    round(df["Reference Speed (pixels/sec)"].mean(), 2),
    "pixels/sec"
)
