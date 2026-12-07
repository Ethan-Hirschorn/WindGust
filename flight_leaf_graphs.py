
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# ==========================================
# SETTINGS
# ==========================================

CSV_FILE = "leaf_combined.csv"
OUTPUT = Path("flight_graphs")
OUTPUT.mkdir(exist_ok=True)

TOP_N = 5

# ==========================================
# LOAD THE DATA
# ==========================================

df = pd.read_csv(CSV_FILE)

# Match columns by position so shortened or
# slightly different column headers still work.
df = df.iloc[:, :8].copy()
df.columns = [
    "Frame",
    "Time",
    "Leaf_ID",
    "X",
    "Y",
    "Displacement",
    "Speed",
    "Area"
]

for col in df.columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df = df.dropna(subset=[
    "Frame", "Time", "Leaf_ID", "X", "Y"
])

df = df.sort_values(["Leaf_ID", "Frame"])

# Pick leaves tracked in the most frames
counts = df.groupby("Leaf_ID").size()
selected = counts.nlargest(TOP_N).index.tolist()

print("Total leaf IDs:", df["Leaf_ID"].nunique())
print("Total measurements:", len(df))
print("Selected leaf IDs:", selected)

# ==========================================
# GRAPH 1: LEAF SPEED OVER TIME
# ==========================================

plt.figure(figsize=(12, 6))

for leaf_id in selected:
    leaf = df[df["Leaf_ID"] == leaf_id]

    # Points rather than connected lines:
    # detections may have gaps between frames.
    plt.scatter(
        leaf["Time"],
        leaf["Speed"],
        s=18,
        alpha=0.75,
        label=f"Leaf {int(leaf_id)}"
    )

plt.title("Drone Flight: Leaf Motion Over Time")
plt.xlabel("Time (seconds)")
plt.ylabel("Apparent Speed (pixels/second)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT / "leaf_speed_over_time.png",
    dpi=300
)

# ==========================================
# GRAPH 2: LEAF MOVEMENT PATHS
# ==========================================

plt.figure(figsize=(10, 7))

for leaf_id in selected:
    leaf = df[df["Leaf_ID"] == leaf_id].copy()

    # Break tracks where detections skip frames
    gaps = leaf["Frame"].diff().fillna(1) > 1
    segments = gaps.cumsum()

    first = True
    for _, segment in leaf.groupby(segments):
        plt.plot(
            segment["X"],
            segment["Y"],
            marker="o",
            markersize=3,
            linewidth=1.5,
            label=f"Leaf {int(leaf_id)}" if first else None
        )
        first = False

plt.gca().invert_yaxis()
plt.title("Drone Flight: Tracked Leaf Movement")
plt.xlabel("Horizontal Position (pixels)")
plt.ylabel("Vertical Position (pixels)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT / "leaf_movement_paths.png",
    dpi=300
)

# ==========================================
# GRAPH 3: LEAF AREA OVER TIME
# ==========================================

plt.figure(figsize=(12, 6))

for leaf_id in selected:
    leaf = df[df["Leaf_ID"] == leaf_id]

    plt.scatter(
        leaf["Time"],
        leaf["Area"],
        s=18,
        alpha=0.75,
        label=f"Leaf {int(leaf_id)}"
    )

plt.title("Drone Flight: Detected Leaf Area")
plt.xlabel("Time (seconds)")
plt.ylabel("Leaf Area (pixels squared)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT / "leaf_area_over_time.png",
    dpi=300
)

# ==========================================
# GRAPH 4: DETECTIONS PER SECOND
# ==========================================

df["Second"] = np.floor(df["Time"]).astype(int)

detections = df.groupby("Second").size()

plt.figure(figsize=(12, 6))

plt.bar(
    detections.index,
    detections.values
)

plt.title("Drone Flight: Leaf Detections Per Second")
plt.xlabel("Video Time (seconds)")
plt.ylabel("Number of Detection Records")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT / "detections_per_second.png",
    dpi=300
)

# ==========================================
# SUMMARY CSV
# ==========================================

summary = df.groupby("Leaf_ID").agg(
    Frames_Detected=("Frame", "count"),
    Average_Speed=("Speed", "mean"),
    Maximum_Speed=("Speed", "max"),
    Average_Area=("Area", "mean")
).reset_index()

summary.to_csv(
    OUTPUT / "leaf_summary.csv",
    index=False
)

print("\nAnalysis complete!")
print("Graphs saved in:", OUTPUT.resolve())

plt.show()
