import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from calibration import Recording, apply

ROOT = Path(__file__).resolve().parents[1]

VOXEL = 0.1
MAX_RANGE = 40.0
CELL = 0.5

name = sys.argv[1]
recording = Recording(name)
lidar_to_front = {"front": np.eye(4), "rear": recording.front_from_rear}

odometry = np.load(ROOT / "data_samples/calib/results/gs_pilot/cache" / f"odom_{name}.npz")
pose_t = odometry["t"]
poses = np.tile(np.eye(4), (len(pose_t), 1, 1))
poses[:, :3, :3] = Rotation.from_quat(odometry["q"]).as_matrix()
poses[:, :3, 3] = odometry["p"]
poses = recording.torso_from_front @ np.linalg.inv(poses[0]) @ poses

points, sweep_id, lidar_id = [], [], []
lidars = {side: recording.lidar(side) for side in ("front", "rear")}
front_stamps = lidars["front"]["stamps"]
rear_stamps = lidars["rear"]["stamps"]
sweeps = range(3, len(front_stamps) - 2)
origins = np.zeros((len(sweeps), 2, 3))

for k, front_k in enumerate(sweeps):
    rear_k = np.argmin(np.abs(rear_stamps - front_stamps[front_k]))
    for i, (lidar, scan_id) in enumerate((("front", front_k), ("rear", rear_k))):
        scan = lidars[lidar]
        start, stop = scan["offsets"][scan_id:scan_id + 2]
        xyz = scan["xyz"][start:stop].astype(float)
        close = np.linalg.norm(xyz, axis=1) < MAX_RANGE
        xyz = apply(lidar_to_front[lidar], xyz[close])

        x, y, z = apply(recording.torso_from_front, xyz).T
        body = (abs(x) < 0.6) & (abs(y) < 0.35) & (z > -0.7) & (z < 0.15)
        xyz, t = xyz[~body], scan["t"][start:stop][close][~body]

        T = poses[np.round((t - pose_t[0]) * 1000).astype(int)]
        world = np.einsum("nij,nj->ni", T[:, :3, :3], xyz) + T[:, :3, 3]

        _, keep = np.unique(np.floor(world / VOXEL), axis=0, return_index=True)
        points.append(world[keep])
        sweep_id.append(np.full(len(keep), k))
        lidar_id.append(np.full(len(keep), i))
        origins[k, i] = (T[len(T) // 2] @ lidar_to_front[lidar])[:3, 3]

points = np.concatenate(points)

sweep_id = np.concatenate(sweep_id)
cells = np.column_stack([np.floor(points[:, :2] / CELL), sweep_id // 50])
_, cell = np.unique(cells, axis=0, return_inverse=True)
order = np.lexsort((points[:, 2], cell))
start = np.searchsorted(cell[order], np.arange(cell.max() + 1))
count = np.bincount(cell)
ground = points[order[start + (0.05 * count).astype(int)], 2]
height = points[:, 2] - ground[cell]

out = ROOT / "data_samples/dynamic" / name
out.mkdir(parents=True, exist_ok=True)
np.savez(out / "points.npz", points=points.astype(np.float32), height=height.astype(np.float32),
         sweep=sweep_id.astype(np.int16), lidar=np.concatenate(lidar_id).astype(np.int8),
         origins=origins, times=front_stamps[3:-2] / 1e9, pose_t=pose_t, poses=poses)
print(f"{name}: {len(sweeps)} sweeps, {len(points) / 1e6:.1f} M points")
