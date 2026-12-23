import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))
from calibration import Recording

name, first = sys.argv[1], int(sys.argv[2]) * 10
recording = Recording(name)
folder = ROOT / "data_samples/dynamic"
data = np.load(folder / name / "points.npz")
points, sweep, height, times, pose_t, poses = [data[k] for k in ("points", "sweep", "height", "times", "pose_t", "poses")]
out = folder / "annotation" / f"new_{name}_{first // 10}"
out.mkdir(parents=True)

moments = list(range(first + 10, first + 100, 20))
scan = np.flatnonzero(np.isin(sweep, moments))
visible_anywhere = np.zeros(len(scan), bool)
photos = []
for k in moments:
    mine = np.flatnonzero(sweep[scan] == k)
    ids = scan[mine]
    for camera in recording.camera_from_lidar:
        stamps = recording.times(camera)
        frames = []
        for shift in (-30, -10, 0, 10, 30):
            frame = np.argmin(np.abs(stamps - times[k + shift] - 0.05))
            file = f"photo_{k}_{camera}_{shift:+d}.jpg"
            shutil.copy(recording.path / recording.frames[camera][frame]["file"], out / file)
            frames.append(file)
        frame = np.argmin(np.abs(stamps - times[k] - 0.05))
        pose = poses[np.argmin(np.abs(pose_t - stamps[frame]))]
        width = cv2.imread(str(out / frames[2])).shape[1]
        pixels, visible, xyz = recording.project(camera, pose, points[ids], width)
        rows = np.column_stack([pixels, 100 * np.linalg.norm(xyz, axis=1), 100 * height[ids], ids])
        point_file = f"points_{k}_{camera}.json"
        (out / point_file).write_text(json.dumps(rows[visible].round().astype(int).tolist()))
        visible_anywhere[mine[visible]] = True
        photos.append({"file": frames[2], "frames": frames, "points": point_file,
                       "title": f"{camera} camera, second {k / 10:.0f}", "scan": k, "camera": camera})

(out / "piece.json").write_text(json.dumps({"mode": "full", "photos": photos}))
(out / "answers.json").write_text(json.dumps({"mode": "full", "boxes": {}, "boxes_done": 0}))
np.savez_compressed(out / "points.npz", index=scan, visible=visible_anywhere,
                    sweep=sweep[scan], height=height[scan], points=points[scan])
print(f"{out.name}: {len(photos)} photos, {len(scan)} points")
