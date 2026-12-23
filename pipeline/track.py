import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from sklearn.cluster import DBSCAN

ROOT = Path(__file__).resolve().parents[1]
MIN_HEIGHT, MAX_HEIGHT = 0.2, 3.0
EPS, MIN_POINTS = 0.4, 5
GATE = 0.8
MAX_GAP = 5
MIN_LENGTH = 5
MOVING_SHARE, STATIC_SHARE = 0.5, 0.2

name = sys.argv[1]
folder = ROOT / "data_samples/dynamic" / name
data, teachers = np.load(folder / "points.npz"), np.load(folder / "teachers.npz")
points, height, sweep = data["points"], data["height"], data["sweep"].astype(int)
n_sweeps = len(data["times"])
borders = np.searchsorted(sweep, np.arange(n_sweeps + 1))
marked = teachers["dufo"].astype(float) + teachers["normals"]

track_of_point = np.full(len(points), -1)
tracks = []

for k in range(n_sweeps):
    index = np.arange(borders[k], borders[k + 1])
    index = index[(height[index] > MIN_HEIGHT) & (height[index] < MAX_HEIGHT)]
    if len(index) < MIN_POINTS:
        continue
    cluster = DBSCAN(eps=EPS, min_samples=MIN_POINTS).fit_predict(points[index])
    members = [index[cluster == c] for c in range(cluster.max() + 1)]
    centres = np.array([points[m, :2].mean(axis=0) for m in members]).reshape(-1, 2)

    active = [t for t in range(len(tracks)) if k - tracks[t]["sweep"][-1] <= MAX_GAP]
    predicted = np.array([tracks[t]["centre"][-1] + tracks[t]["velocity"] * (k - tracks[t]["sweep"][-1])
                          for t in active]).reshape(-1, 2)
    distance = cdist(predicted, centres)
    match = {c: active[a] for a, c in zip(*linear_sum_assignment(distance)) if distance[a, c] < GATE}

    for c, m in enumerate(members):
        if c not in match:
            match[c] = len(tracks)
            tracks.append({"sweep": [], "centre": [], "size": [], "marked": [], "velocity": np.zeros(2)})
        track = tracks[match[c]]
        if track["sweep"]:
            step = (centres[c] - track["centre"][-1]) / (k - track["sweep"][-1])
            track["velocity"] = 0.7 * track["velocity"] + 0.3 * step
        track["sweep"].append(k)
        track["centre"].append(centres[c])
        track["size"].append(np.linalg.norm(np.ptp(points[m, :2], axis=0)))
        track["marked"].append((marked[m] / 2).mean())
        track_of_point[m] = match[c]

length = np.array([len(t["sweep"]) for t in tracks])
travelled = np.array([np.linalg.norm(np.mean(t["centre"][-3:], axis=0) - np.mean(t["centre"][:3], axis=0)) for t in tracks])
size = np.array([np.median(t["size"]) for t in tracks])
share = np.array([np.mean(t["marked"]) for t in tracks])

moving = (share > MOVING_SHARE) & (travelled > size) & (length >= MIN_LENGTH)
track_label = np.where(moving, 1, np.where(share < STATIC_SHARE, 0, 2))
in_track = track_of_point >= 0
label = np.where(marked > 0, 2, 0)
label[in_track] = track_label[track_of_point[in_track]]

index = np.flatnonzero(label == 1)
piece = track_of_point[index] * 100 + sweep[index] // 10
piece_share = np.bincount(piece, marked[index] / 2) / np.maximum(np.bincount(piece), 1)
label[index[piece_share[piece] < STATIC_SHARE]] = 2

np.savez(folder / "labels.npz", label=label.astype(np.int8), track=track_of_point.astype(np.int32),
         length=length, travelled=travelled, size=size, share=share)
print(f"{name}: {len(tracks)} tracks, {moving.sum()} moving")
