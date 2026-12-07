
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Load the regional motion measurements
df = pd.read_csv("professor_regions_flight3(1).csv")

# Create 1-second time windows
df["Window"] = np.floor(df["Time (s)"]).astype(int)

results = []

# Calculate RMS for every region and time window
for (region, window), group in df.groupby(
    ["Region", "Window"], sort=True
):
    # Avoid incomplete or very short windows
    if len(group) < 30:
        continue

    vx = group["Mean Vx (pixels/sec)"].to_numpy()
    vy = group["Mean Vy (pixels/sec)"].to_numpy()

    # Find average velocity in this window
    mean_vx = np.mean(vx)
    mean_vy = np.mean(vy)

    # Calculate fluctuations around the average
    vx_fluct = vx - mean_vx
    vy_fluct = vy - mean_vy

    # RMS fluctuation for each direction
    rms_vx = np.sqrt(np.mean(vx_fluct ** 2))
    rms_vy = np.sqrt(np.mean(vy_fluct ** 2))

    # Combined RMS fluctuation
    total_rms = np.sqrt(rms_vx ** 2 + rms_vy ** 2)

    results.append({
        "Region": region,
        "Window Start (s)": window,
        "Window End (s)": window + 1,
        "Samples": len(group),
        "RMS Vx (pixels/sec)": round(rms_vx, 3),
        "RMS Vy (pixels/sec)": round(rms_vy, 3),
        "Total RMS (pixels/sec)": round(total_rms, 3)
    })

# Create results table
rms_df = pd.DataFrame(results)

if rms_df.empty:
    raise RuntimeError("No valid RMS windows found")

# Save results
rms_df.to_csv("professor_windowed_rms.csv", index=False)

print("Windowed RMS calculations complete!")
print(rms_df.head(10).to_string(index=False))

# Plot selected regions for initial comparison
selected_regions = [5, 6, 12]

plt.figure(figsize=(11, 6))

for region in selected_regions:
    data = rms_df[rms_df["Region"] == region]

    time = (
        data["Window Start (s)"]
        + data["Window End (s)"]
    ) / 2

    plt.plot(
        time,
        data["Total RMS (pixels/sec)"],
        marker="o",
        markersize=3,
        label=f"Region {region}"
    )

plt.xlabel("Time (seconds)")
plt.ylabel("RMS Motion (pixels/second)")
plt.title("Vegetation Motion Over Time")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig("professor_rms_graph.png", dpi=150)
plt.show()

# Compare average RMS across all 16 regions
average_rms = rms_df.groupby("Region")[
    "Total RMS (pixels/sec)"
].mean()

plt.figure(figsize=(10, 5))
plt.bar(average_rms.index, average_rms.values)

plt.xlabel("Region")
plt.ylabel("Average Windowed RMS (pixels/second)")
plt.title("Average RMS Motion by Region")
plt.xticks(range(1, 17))
plt.grid(axis="y")
plt.tight_layout()

plt.savefig("professor_regions_comparison.png", dpi=150)
plt.show()

print("Saved professor_windowed_rms.csv")
print("Saved professor_rms_graph.png")
print("Saved professor_regions_comparison.png")
