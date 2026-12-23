import json
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
CALIB = ROOT / "data_samples/calib"


def apply(transform, points):
    return points @ transform[:3, :3].T + transform[:3, 3]


class Recording:
    def __init__(self, name):
        self.path = CALIB / "windows" / name
        robot = json.loads((self.path / "meta.json").read_text())["robot"]
        self.frames = json.loads((self.path / "cams.json").read_text())
        folder = ROOT / "kb/fleet-configuration" / robot / "calibrations"
        if not (folder / "intrinsics/cameras.yaml").exists():
            folder = ROOT / "kb/fleet-configuration-add-teleop-apps" / robot / "calibrations"
        self.intrinsics = yaml.safe_load((folder / "intrinsics/cameras.yaml").read_text())
        ext = yaml.safe_load((folder / "extrinsics/static.yaml").read_text())
        lidar = ext["lidar_front"]
        self.front_from_rear = np.array(lidar["lidar_rear"])
        self.torso_from_front = np.array(ext["torso"]["lidar_front"])

        corrected = json.loads((CALIB / "results/proc3" / f"{robot}.json").read_text())
        self.offset = corrected["chunks"][name]["tau_ms"] / 1000
        self.camera_from_lidar = {}
        for camera in ("front", "rear", "left", "right"):
            if camera in ("front", "rear"):
                pose = np.array(lidar[f"camera_{camera}_rt"])
            else:
                pose = np.array(lidar["camera_front_rt"]) @ ext["camera_front_kb"][f"camera_{camera}_kb"]
            angles = corrected["robot_level"]["rotation_deg"][camera]
            correction = np.eye(4)
            correction[:3, :3] = Rotation.from_rotvec(np.radians(angles)).as_matrix()
            self.camera_from_lidar[camera] = correction @ np.linalg.inv(pose)

    def lidar(self, side):
        with np.load(self.path / f"lidar_{side}.npz") as data:
            return {key: data[key] for key in ("stamps", "offsets", "xyz", "t")}

    def times(self, camera):
        return np.array([f["stamp_ns"] for f in self.frames[camera]]) / 1e9 - self.offset

    def project(self, camera, pose, points, width):
        lens = self.intrinsics[f"camera_{camera}"]["kannala_brandt"]
        matrix = np.array(lens["camera_matrix"])
        k1, k2, k3, k4 = lens["distortion_coeffs"][:4]
        w, h = lens["resolution"]
        xyz = apply(self.camera_from_lidar[camera] @ np.linalg.inv(pose), points)
        x, y, z = xyz.T
        radius = np.hypot(x, y)
        angle = np.arctan2(radius, z)
        a = angle ** 2
        scale = angle * (1 + a * (k1 + a * (k2 + a * (k3 + a * k4)))) / np.maximum(radius, 1e-12)
        u = matrix[0, 0] * x * scale + matrix[0, 2]
        v = matrix[1, 1] * y * scale + matrix[1, 2]
        visible = (angle < np.radians(85)) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
        return np.column_stack((u, v)) * (width / w), visible, xyz
