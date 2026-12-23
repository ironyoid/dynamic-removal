import sys
from pathlib import Path

import numpy as np
from dufomap import dufomap
from dynfilter3d import DetectorCore, Params

ROOT = Path(__file__).resolve().parents[1]
GROUND = 0.2
NORMALS_THRESHOLD = 0.3

name = sys.argv[1]
folder = ROOT / "data_samples/dynamic" / name
data = np.load(folder / "points.npz")
points, sweep, lidar, height = data["points"], data["sweep"], data["lidar"], data["height"]
origins, times = data["origins"], data["times"]
n_sweeps = len(times)

scan_id = sweep.astype(int) * 2 + lidar
borders = np.searchsorted(scan_id, np.arange(2 * n_sweeps + 1))
scans = [slice(borders[i], borders[i + 1]) for i in range(2 * n_sweeps)]
scan_poses = [[*origins[i // 2, i % 2], 1, 0, 0, 0] for i in range(2 * n_sweeps)]

dufo = dufomap(0.1, 0.2, 1)
for scan, pose in zip(scans, scan_poses):
    dufo.run(points[scan], pose, cloud_transform=False)
dufo.oncePropagateCluster(if_propagate=True, if_cluster=False)
dufo_label = np.concatenate([dufo.segment(points[scan], pose, cloud_transform=False)
                             for scan, pose in zip(scans, scan_poses)]).astype(bool)

params = Params()
params.dynamic_threshold = NORMALS_THRESHOLD
middle = params.window_size // 2
detector = DetectorCore(params)
normals_label = np.zeros(len(points), bool)
for k in range(n_sweeps):
    detector.push(points[borders[2 * k]:borders[2 * k + 2]], times[k] - times[0])
    if k >= params.window_size - 1:
        a, b = borders[2 * (k - middle)], borders[2 * (k - middle) + 2]
        static = detector.classify_at(middle)
        normals_label[a:b] = True
        normals_label[a + np.array(static, dtype=int)] = False

above = height > GROUND
dufo_label &= above
normals_label &= above
np.savez(folder / "teachers.npz", dufo=dufo_label, normals=normals_label)

print(f"{name}: DUFOMap {dufo_label.sum()} points, normal filter {normals_label.sum()} points")
