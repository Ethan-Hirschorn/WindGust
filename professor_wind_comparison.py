
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ==========================================
# 1. INPUT FILES
# ==========================================

video_path = "V04_R1_F35_P1_Wind_04.06ms.mp4"
wind_path = "V04_R1_F35_P1_Wind_04.06ms.txt"

# Divide video into 16 regions
rows = 4
cols = 4

# Regions we want to compare
selected_regions = [5, 6, 12]

# ==========================================
# 2. OPEN PROFESSOR'S VIDEO
# ==========================================

cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    raise RuntimeError("Could not open video!")

fps = cap.get(cv2.CAP_PROP_FPS)

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

if fps <= 0:
    cap.release()
    raise RuntimeError("Invalid video FPS")

print("Video opened successfully!")
print("FPS:", fps)
print("Resolution:", width, "x", height)

success, previous_frame = cap.read()

if not success:
    cap.release()
    raise RuntimeError("Could not read first frame")

previous_gray = cv2.cvtColor(
    previous_frame,
    cv2.COLOR_BGR2GRAY
)

# Store motion measurements
measurements = []

frame_number = 1

# ==========================================
# 3. CALCULATE OPTICAL FLOW
# ==========================================

while True:

    success, frame = cap.read()

    if not success:
        break

    gray = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY
    )

    # Calculate movement between frames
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

    # Convert movement to pixels/second
    vx = flow[..., 0] * fps
    vy = flow[..., 1] * fps

    region_id = 1

    for r in range(rows):
        for c in range(cols):

            x1 = c * width // cols
            x2 = (c + 1) * width // cols

            y1 = r * height // rows
            y2 = (r + 1) * height // rows

            # Extract motion for this region
            region_vx = vx[y1:y2, x1:x2]
            region_vy = vy[y1:y2, x1:x2]

            mean_vx = float(np.mean(region_vx))
            mean_vy = float(np.mean(region_vy))

            magnitude = np.hypot(
                region_vx,
                region_vy
            )

            mean_speed = float(np.mean(magnitude))

            measurements.append({
                "Region": region_id,
                "Frame": frame_number,
                "Time (s)": frame_number / fps,
                "Mean Vx": mean_vx,
                "Mean Vy": mean_vy,
                "Mean Speed": mean_speed
            })

            region_id += 1

    previous_gray = gray

    frame_number += 1

    if frame_number % 100 == 0:
        print(f"Processed {frame_number} frames")

cap.release()

# Save frame-by-frame measurements
motion_df = pd.DataFrame(measurements)

if motion_df.empty:
    raise RuntimeError("No motion measurements collected")

motion_df.to_csv(
    "professor_406_regions.csv",
    index=False
)

print("Optical flow analysis complete!")

# ==========================================
# 4. CALCULATE RMS EVERY SECOND
# ==========================================

motion_df["Window"] = np.floor(
    motion_df["Time (s)"]
).astype(int)

rms_results = []

for (region, window), group in motion_df.groupby(
    ["Region", "Window"]
):

    # Skip incomplete windows
    if len(group) < fps * 0.9:
        continue

    vx = group["Mean Vx"].to_numpy()
    vy = group["Mean Vy"].to_numpy()

    # Remove average motion
    vx_fluct = vx - np.mean(vx)
    vy_fluct = vy - np.mean(vy)

    # RMS fluctuations
    rms_vx = np.sqrt(
        np.mean(vx_fluct ** 2)
    )

    rms_vy = np.sqrt(
        np.mean(vy_fluct ** 2)
    )

    total_rms = np.sqrt(
        rms_vx ** 2 + rms_vy ** 2
    )

    rms_results.append({
        "Region": region,
        "Time (s)": window + 0.5,
        "RMS Vx": rms_vx,
        "RMS Vy": rms_vy,
        "Total RMS": total_rms
    })

rms_df = pd.DataFrame(rms_results)

if rms_df.empty:
    raise RuntimeError("No complete RMS windows found")

rms_df.to_csv(
    "professor_406_windowed_rms.csv",
    index=False
)

print("RMS calculations complete!")

# ==========================================
# 5. LOAD PROFESSOR'S WIND DATA
# ==========================================

wind_df = pd.read_csv(
    wind_path,
    sep=r"\s+",
    engine="python"
)

wind_df.columns = wind_df.columns.str.strip()

reference_wind = pd.to_numeric(
    wind_df["WindS_ref"],
    errors="coerce"
).dropna().reset_index(drop=True)

vegetation_wind = pd.to_numeric(
    wind_df["WindS_veg"],
    errors="coerce"
).reset_index(drop=True)

print("\nPROFESSOR'S WIND DATA")
print("--------------------------")

print("Number of measurements:", len(reference_wind))

print(
    "Average reference wind speed:",
    round(reference_wind.mean(), 2),
    "m/s"
)

print(
    "Minimum wind speed:",
    round(reference_wind.min(), 2),
    "m/s"
)

print(
    "Maximum wind speed:",
    round(reference_wind.max(), 2),
    "m/s"
)

# ==========================================
# 6. GRAPH OUR RMS VEGETATION MOTION
# ==========================================

plt.figure(figsize=(11, 6))

for region in selected_regions:

    data = rms_df[
        rms_df["Region"] == region
    ]

    plt.plot(
        data["Time (s)"],
        data["Total RMS"],
        label=f"Region {region}"
    )

plt.xlabel("Video Time (seconds)")
plt.ylabel("RMS Motion (pixels/second)")
plt.title("Our Optical Flow Vegetation Measurements")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(
    "professor_406_motion_graph.png",
    dpi=150
)

# ==========================================
# 7. GRAPH ACTUAL WIND SPEED
# ==========================================

plt.figure(figsize=(11, 6))

plt.plot(
    range(len(reference_wind)),
    reference_wind,
    label="Reference Wind Speed",
    color="red"
)

plt.plot(
    range(len(vegetation_wind)),
    vegetation_wind,
    label="Professor's Vegetation Estimate",
    color="orange"
)

plt.xlabel("Measurement Number")
plt.ylabel("Wind Speed (m/s)")
plt.title("Professor's Actual Wind Measurements")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(
    "professor_406_wind_graph.png",
    dpi=150
)

# ==========================================
# 8. CREATE AVERAGE RMS SUMMARY
# ==========================================

selected_data = rms_df[
    rms_df["Region"].isin(selected_regions)
]

average_motion = selected_data.groupby(
    "Time (s)"
)["Total RMS"].mean().reset_index()

average_motion.columns = [
    "Time (s)",
    "Average RMS Motion (pixels/sec)"
]

average_motion.to_csv(
    "professor_406_motion_summary.csv",
    index=False
)

# ==========================================
# 9. FINISHED
# ==========================================

print("\n================================")
print("ANALYSIS COMPLETE!")
print("================================")

print("\nFiles created:")
print("professor_406_regions.csv")
print("professor_406_windowed_rms.csv")
print("professor_406_motion_summary.csv")
print("professor_406_motion_graph.png")
print("professor_406_wind_graph.png")

print("\nIMPORTANT:")
print("Motion is measured in pixels/second.")
print("Reference wind speed is in meters/second.")
print("The datasets are not yet synchronized.")
print("Wind-speed prediction error has NOT been calculated.")

plt.show()
