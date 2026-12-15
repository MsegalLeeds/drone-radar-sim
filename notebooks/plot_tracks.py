import matplotlib.pyplot as plt
from radar_sim.config import RadarConfig
from radar_sim.scenario import run_scenario

cfg = RadarConfig()
targets = [(10.0, 5.0, 0.01),    # drone A, moving away
           (35.0, -5.0, 0.01),   # drone B, approaching
           (22.0, 0.0, 10.0)]    # wall
history = run_scenario(targets, cfg)

for h in history:
    for d in h["detections"]:
        r, v = d.z
        plt.plot(h["t"], r, "k.", markersize=3)
tracks = {}
for h in history:
    for tid, r, v in h["tracks"]:
        tracks.setdefault(tid, []).append((h["t"], r))
for tid, pts in tracks.items():
    ts, rs = zip(*pts)
    plt.plot(ts, rs, "-", linewidth=2, label=f"track {tid}")

plt.xlabel("Time (s)"); plt.ylabel("Range (m)"); plt.legend(); plt.grid()
plt.title("Detections (dots) and Kalman tracks (lines)")
plt.show()