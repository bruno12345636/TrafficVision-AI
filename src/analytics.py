import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("outputs/traffic_stats.csv")

plt.figure(figsize=(10, 5))

plt.plot(df["time_seconds"], df["count_up"], label="Up")
plt.plot(df["time_seconds"], df["count_down"], label="Down")
plt.plot(df["time_seconds"], df["total_count"], label="Total")

plt.xlabel("Time (seconds)")
plt.ylabel("Vehicle count")
plt.title("TrafficVision AI - Traffic Analysis")
plt.legend()
plt.grid(alpha=0.3)
plt.show()