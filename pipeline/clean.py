import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
VOTE = 0.3
LOW, HIGH, RADIUS = 0.1, 0.2, 0.3
VOXEL = 0.05


def vote(track, moving):
    tracked = track >= 0
    ids = track[tracked]
    hits = np.bincount(ids, weights=moving[tracked])
    counts = np.bincount(ids)
    moving[tracked] |= hits[ids] >= VOTE * counts[ids]
    return moving


def add_low_points(removed, points, height, borders):
    result = removed.copy()
    for start, end in zip(borders[:-1], borders[1:]):
        scan = np.arange(start, end)
        upper = scan[removed[scan] & (height[scan] >= HIGH)]
        low = scan[(height[scan] >= LOW) & (height[scan] < HIGH)]
        if len(upper) and len(low):
            distance, _ = cKDTree(points[upper, :2]).query(points[low, :2])
            result[low[distance < RADIUS]] = True
    return result


def save_ply(path, points):
    voxels = np.floor(points / VOXEL).astype(np.int32)
    _, keep = np.unique(voxels, axis=0, return_index=True)
    header = (f"ply\nformat binary_little_endian 1.0\nelement vertex {len(keep)}\n"
              "property float x\nproperty float y\nproperty float z\nend_header\n")
    path.write_bytes(header.encode() + points[keep].astype("<f4").tobytes())


if __name__ == "__main__":
    folder = ROOT / "data_samples/dynamic" / sys.argv[1]
    data = np.load(folder / "points.npz")
    points, height = data["points"], data["height"]
    borders = np.searchsorted(data["sweep"], np.arange(len(data["times"]) + 1))
    track = np.load(folder / "labels.npz")["track"]
    labels = np.load(folder / "final_labels.npz")["label"]
    moving = vote(track, np.load(folder / "mapmos_trained.npz")["belief"] > 0)

    lidar = add_low_points(moving, points, height, borders)
    removed = add_low_points(moving | (labels == 3), points, height, borders)
    np.savez_compressed(folder / "feet.npz", trained=lidar, full=removed)
    save_ply(folder / "map_clean.ply", points[~removed])
    save_ply(folder / "map_removed.ply", points[removed])
    print(f"{folder.name}: removed {removed.sum()} of {len(points)} points")
