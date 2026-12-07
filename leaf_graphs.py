
import pandas as pd
import matplotlib.pyplot as plt

# Load our combined leaf measurements
data = pd.read_csv("leaf_combined.csv")

# Choose which leaf to analyze
leaf_id = 1

# Select measurements for this leaf
leaf = data[data["Leaf ID"] == leaf_id].copy()

# Sort by time
leaf = leaf.sort_values("Time (s)")

if leaf.empty:
    raise ValueError(f"Leaf ID {leaf_id} was not found.")

# Graph 1: Leaf position over time
plt.figure(figsize=(10, 5))

plt.plot(leaf["Time (s)"], leaf["X (pixels)"],
         label="Horizontal Position")

plt.plot(leaf["Time (s)"], leaf["Y (pixels)"],
         label="Vertical Position")

plt.xlabel("Time (seconds)")
plt.ylabel("Position (pixels)")
plt.title(f"Leaf #{leaf_id}: Position vs. Time")
plt.legend()
plt.grid(True)

plt.savefig("leaf_position.png")
plt.show()

# Graph 2: Leaf speed over time
plt.figure(figsize=(10, 5))

plt.plot(
    leaf["Time (s)"],
    leaf["Speed (pixels/sec)"]
)

plt.xlabel("Time (seconds)")
plt.ylabel("Speed (pixels/second)")
plt.title(f"Leaf #{leaf_id}: Apparent Speed vs. Time")
plt.grid(True)

plt.savefig("leaf_speed.png")
plt.show()

# Graph 3: Leaf area over time
plt.figure(figsize=(10, 5))

plt.plot(
    leaf["Time (s)"],
    leaf["Area (pixels^2)"]
)

plt.xlabel("Time (seconds)")
plt.ylabel("Projected Area (pixels squared)")
plt.title(f"Leaf #{leaf_id}: Area vs. Time")
plt.grid(True)

plt.savefig("leaf_area.png")
plt.show()

print("All graphs saved successfully!")
