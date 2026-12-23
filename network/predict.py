import sys
from pathlib import Path

import numpy as np
import torch
from mapmos.mapping import VoxelHashMap

from net import forward, load_network, rows

ROOT = Path(__file__).resolve().parents[1]
MAP_VOXEL, MAP_POINTS, MAP_RANGE = 0.5, 20, 100.0
NETWORK_RANGE = 50.0
BELIEF_VOXEL, BELIEF_RANGE = 0.25, 150.0
DELAY = 10

name = sys.argv[1]
if "--original" in sys.argv:
    weights = ROOT / "third_party/mapmos_weights/mapmos.ckpt"
    output = "mapmos.npz"
else:
    weights = ROOT / "data_samples/dynamic/training/best.ckpt"
    output = "mapmos_trained.npz"
folder = ROOT / "data_samples/dynamic" / name
data = np.load(folder / "points.npz")
points, sweep = data["points"].astype(np.float64), data["sweep"].astype(int)
robot = data["origins"].mean(axis=1)
n_sweeps = len(robot)
borders = np.searchsorted(sweep, np.arange(n_sweeps + 1))

network = load_network(weights).eval()
local_map = VoxelHashMap(MAP_VOXEL, MAP_RANGE, MAP_POINTS)
belief_map = VoxelHashMap(BELIEF_VOXEL, BELIEF_RANGE)
belief = np.zeros(len(points), np.float32)

for k in range(n_sweeps):
    scan = points[borders[k]:borders[k + 1]]
    map_points, map_number = local_map.point_cloud_with_timestamps()

    if k > 0:
        near = np.linalg.norm(map_points - robot[k], axis=1) < NETWORK_RANGE
        map_points, map_number = map_points[near], map_number[near]
        batch = torch.vstack([rows(scan, 0, k), rows(map_points, -1, map_number)])
        with torch.no_grad():
            out = forward(network, batch).cpu().numpy()
        torch.cuda.empty_cache()
        scan_logit, map_logit = out[:len(scan)], out[len(scan):]
        moving = map_logit > 0
        update_points = np.vstack([scan, map_points[moving]])
        update_logits = np.concatenate([scan_logit, map_logit[moving]])
        belief_map.update_belief(update_points, update_logits.astype(float))
        belief_map.remove_voxels_far_from_location(robot[k])

    late = k - DELAY
    if late >= 0:
        belief[borders[late]:borders[late + 1]] = belief_map.get_belief(points[borders[late]:borders[late + 1]])

    _, keep = np.unique(np.floor(scan / (MAP_VOXEL / 2)), axis=0, return_index=True)
    shift = np.eye(4)
    shift[:3, 3] = robot[k]
    local_map.update(scan[np.sort(keep)] - robot[k], shift, k)

for late in range(max(n_sweeps - DELAY, 0), n_sweeps):
    belief[borders[late]:borders[late + 1]] = belief_map.get_belief(points[borders[late]:borders[late + 1]])

np.savez(folder / output, belief=belief)
print(f"{name}: {output}, {(belief > 0).sum()} moving points")
