"""Animate the full radar pipeline on the crossing-drones scenario.

Left: the range-Doppler map each frame (after clutter removal), with CFAR detections
and confirmed Kalman tracks. Right: range against time as the tracks build up.

Run from the project root:  uv run python scripts/animate_tracking.py
Writes docs/tracking.gif
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

from radar_sim.config import RadarConfig
from radar_sim.signal import simulate_frame, add_noise
from radar_sim.processing import range_doppler_map, remove_static_clutter, detect
from radar_sim.tracking import Tracker

cfg = RadarConfig()
DT, N_FRAMES = 0.05, 60
TARGETS = [(10.0, 5.0, 0.01),    # drone A: moving away
           (35.0, -5.0, 0.01),   # drone B: approaching
           (22.0, 0.0, 10.0)]    # wall, 1,000x a drone's RCS
V_LIM = 12.0                     # zoom the velocity axis so the drones are visible
COLOURS = ["tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple"]

# ---- run the radar once, keeping everything needed for drawing -----------------
rng = np.random.default_rng(0)
tracker = Tracker(cfg)
frames = []
for k in range(N_FRAMES):
    t = k * DT
    ranges = [r0 + v * t for r0, v, _ in TARGETS]
    vels = [v for _, v, _ in TARGETS]
    amps = [cfg.amplitude(rcs, r) for (_, _, rcs), r in zip(TARGETS, ranges)]
    frame = add_noise(simulate_frame(ranges, vels, amps, cfg), cfg, rng)

    power = range_doppler_map(remove_static_clutter(frame), window=True) ** 2
    dets = detect(frame, cfg, t)
    tracks = [(trk.id, trk.kf.x[0], trk.kf.x[1]) for trk in tracker.step(dets, DT)]
    frames.append({"t": t, "rd_db": 10 * np.log10(power + 1e-12),
                   "true": ranges[:2], "dets": [d.z for d in dets],   # [range, velocity] of each
                   "tracks": tracks})

# ---- figure ---------------------------------------------------------------------
v_axis = (np.arange(cfg.n_chirps) - cfg.n_chirps // 2) * cfg.velocity_resolution
rows = np.abs(v_axis) <= V_LIM
floor = np.median(frames[0]["rd_db"])

fig, (ax_rd, ax_rt) = plt.subplots(1, 2, figsize=(12, 5), gridspec_kw={"width_ratios": [1.1, 1]})
fig.subplots_adjust(left=0.06, right=0.98, top=0.86, bottom=0.11, wspace=0.18)

img = ax_rd.imshow(frames[0]["rd_db"][rows], aspect="auto", origin="lower", cmap="viridis",
                   extent=[0, cfg.max_range, v_axis[rows][0], v_axis[rows][-1]],
                   vmin=floor + 5, vmax=floor + 55)
ax_rd.axvline(22.0, color="w", ls=":", lw=1)
ax_rd.text(22.4, -V_LIM + 0.6, "wall: removed\nby clutter filter", color="w", fontsize=8, va="bottom")
det_plot, = ax_rd.plot([], [], "o", mfc="none", mec="w", ms=12, mew=1.2, label="CFAR detection")
track_marks = ax_rd.scatter([], [], s=90, marker="+", linewidths=2)
track_labels = [ax_rd.text(0, 0, "", fontsize=9, fontweight="bold") for _ in range(5)]
ax_rd.set_xlabel("Range (m)"); ax_rd.set_ylabel("Radial velocity (m/s)")
ax_rd.set_title("Range-Doppler map (one frame)")
ax_rd.legend(loc="upper right", fontsize=8, framealpha=0.6)

for i in range(2):
    ts = [f["t"] for f in frames]
    ax_rt.plot(ts, [f["true"][i] for f in frames], color="0.75", lw=6, alpha=0.5,
               label="true path" if i == 0 else None, zorder=1)
ax_rt.axhline(22.0, color="0.4", ls=":", lw=1)
ax_rt.text(0.02, 22.3, "wall", color="0.4", fontsize=8)
det_trail, = ax_rt.plot([], [], "k.", ms=3, label="detections", zorder=2)
track_lines = {}
now_line = ax_rt.axvline(0, color="0.3", lw=0.8)
ax_rt.set_xlim(0, (N_FRAMES - 1) * DT); ax_rt.set_ylim(0, cfg.max_range)
ax_rt.set_xlabel("Time (s)"); ax_rt.set_ylabel("Range (m)")
ax_rt.set_title("Kalman tracks over time"); ax_rt.grid(alpha=0.3)
ax_rt.legend(loc="upper right", fontsize=8)
suptitle = fig.suptitle("", fontsize=12)

trail_t, trail_r = [], []
history = {}


def draw(k):
    f = frames[k]
    img.set_data(f["rd_db"][rows])

    det_plot.set_data([r for r, _ in f["dets"]], [v for _, v in f["dets"]])
    pts = [(r, v) for _, r, v in f["tracks"]]
    track_marks.set_offsets(pts if pts else np.empty((0, 2)))
    track_marks.set_color([COLOURS[(tid - 1) % 5] for tid, _, _ in f["tracks"]])
    for lab in track_labels:
        lab.set_text("")
    for lab, (tid, r, v) in zip(track_labels, f["tracks"]):
        lab.set_position((r + 0.8, np.clip(v, -V_LIM + 1, V_LIM - 1) + 0.6))
        lab.set_text(f"track {tid}")
        lab.set_color(COLOURS[(tid - 1) % 5])

    for r, _ in f["dets"]:
        trail_t.append(f["t"]); trail_r.append(r)
    det_trail.set_data(trail_t, trail_r)
    for tid, r, _ in f["tracks"]:
        history.setdefault(tid, ([], []))
        history[tid][0].append(f["t"]); history[tid][1].append(r)
        if tid not in track_lines:
            track_lines[tid], = ax_rt.plot([], [], lw=2.2, color=COLOURS[(tid - 1) % 5],
                                           label=f"track {tid}", zorder=3)
            ax_rt.legend(loc="upper right", fontsize=8)
        track_lines[tid].set_data(*history[tid])
    now_line.set_xdata([f["t"], f["t"]])

    n_false = max(0, len(f["dets"]) - 2)
    extra = f"  ({n_false} false alarm{'s' if n_false != 1 else ''}, ignored)" if n_false else ""
    suptitle.set_text(f"t = {f['t']:.2f} s   ·   {len(f['dets'])} detections{extra}   ·   "
                      f"{len(f['tracks'])} confirmed tracks")
    return []


anim = FuncAnimation(fig, draw, frames=N_FRAMES, interval=100, blit=False)
anim.save("docs/tracking.gif", writer=PillowWriter(fps=10), dpi=80)
print("wrote docs/tracking.gif")
