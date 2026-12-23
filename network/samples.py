from pathlib import Path

import numpy as np
from mapmos.mapping import VoxelHashMap

from split import TRAIN, VALIDATION

ROOT = Path(__file__).resolve().parents[1]
MAP_VOXEL, MAP_POINTS, MAP_RANGE, NETWORK_RANGE = 0.5, 20, 100.0, 50.0
EVERY = 3
MIN_MOVING = 0.001


def point_key(points):
    x, y, z = (np.round(points * 1000).astype(np.int64) + 2**20).T
    return (x << 42) | (y << 21) | z


out = ROOT / "data_samples/dynamic/samples"
out.mkdir(exist_ok=True)

for name in TRAIN + VALIDATION:
    folder = ROOT / "data_samples/dynamic" / name
    data = np.load(folder / "points.npz")
    points, sweep, robot = data["points"].astype(np.float64), data["sweep"].astype(int), data["origins"].mean(axis=1)
    label = np.load(folder / "final_labels.npz")["label"]
    label[label == 3] = 0
    borders = np.searchsorted(sweep, np.arange(len(robot) + 1))
    keys = point_key(points)
    order = np.argsort(keys)
    sorted_keys = keys[order]
    local_map = VoxelHashMap(MAP_VOXEL, MAP_RANGE, MAP_POINTS)
    saved = 0

    for k in range(len(robot)):
        scan, scan_label = points[borders[k]:borders[k + 1]], label[borders[k]:borders[k + 1]]
        if k >= 10 and k % EVERY == 0 and (scan_label == 1).mean() > MIN_MOVING:
            map_points, map_number = local_map.point_cloud_with_timestamps()
            near = np.linalg.norm(map_points - robot[k], axis=1) < NETWORK_RANGE
            map_points, map_number = map_points[near], map_number[near]
            found = order[np.searchsorted(sorted_keys, point_key(map_points)).clip(max=len(keys) - 1)]
            assert (np.abs(points[found] - map_points) < 0.002).all()
            all_points = np.vstack([scan, map_points]) - robot[k]
            np.savez(out / f"{name}_{k:03d}.npz", points=all_points.astype(np.float32),
                     time=np.repeat([0, -1], [len(scan), len(map_points)]).astype(np.int8),
                     number=np.concatenate([np.full(len(scan), k), map_number]).astype(np.int16),
                     label=np.concatenate([scan_label, label[found]]).astype(np.int8))
            saved += 1

        _, keep = np.unique(np.floor(scan / (MAP_VOXEL / 2)), axis=0, return_index=True)
        shift = np.eye(4)
        shift[:3, 3] = robot[k]
        local_map.update(scan[np.sort(keep)] - robot[k], shift, k)
    print(f"{name}: {saved} samples", flush=True)
