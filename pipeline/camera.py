import sys
from pathlib import Path

import numpy as np
import torch
from torchvision.io import read_image
from torchvision.models.detection import MaskRCNN_ResNet50_FPN_V2_Weights, maskrcnn_resnet50_fpn_v2

from calibration import Recording

ROOT = Path(__file__).resolve().parents[1]
CLASSES = torch.tensor([1, 2, 3, 4, 6, 8], device="cuda")
MIN_SCORE = 0.7
MIN_SHARE = 0.5
MIN_PHOTOS = 2

name = sys.argv[1]
folder = ROOT / "data_samples/dynamic" / name
recording = Recording(name)
data = np.load(folder / "points.npz")
points, times, pose_t, poses = [data[k] for k in ("points", "times", "pose_t", "poses")]
borders = np.searchsorted(data["sweep"], np.arange(len(times) + 1))
labels = np.load(folder / "labels.npz")
track, label = labels["track"], labels["label"]
inside = np.zeros(len(labels["length"]))
photos = np.zeros_like(inside)

torch.hub.set_dir(str(ROOT / "third_party/torch_hub"))
network = maskrcnn_resnet50_fpn_v2(weights=MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT).eval().cuda()

for camera in recording.camera_from_lidar:
    frames = recording.frames[camera]
    for frame, stamp in zip(frames[::6], recording.times(camera)[::6]):
        k = np.argmin(np.abs(times + 0.05 - stamp))
        if abs(times[k] + 0.05 - stamp) > 0.06:
            continue
        image = read_image(str(recording.path / frame["file"]))
        with torch.no_grad():
            found = network([image.cuda() / 255])[0]
        keep = (found["scores"] > MIN_SCORE) & torch.isin(found["labels"], CLASSES)
        mask = (found["masks"][keep, 0] > 0.5).any(dim=0).cpu().numpy()

        ids = np.arange(borders[k], borders[k + 1])
        ids = ids[track[ids] >= 0]
        pose = poses[np.argmin(np.abs(pose_t - stamp))]
        pixels, visible, _ = recording.project(camera, pose, points[ids], image.shape[2])
        u, v = pixels[visible].astype(int).T
        tracks = track[ids[visible]]
        hits = np.bincount(tracks, weights=mask[v, u], minlength=len(photos))
        count = np.bincount(tracks, minlength=len(photos))
        seen = count >= 5
        inside[seen] += hits[seen] / count[seen]
        photos[seen] += 1

share = inside / np.maximum(photos, 1)
detected = (share > MIN_SHARE) & (photos >= MIN_PHOTOS)
matched = (track >= 0) & (label != 1)
label[matched] = np.where(detected[track[matched]], 3, label[matched])
np.savez(folder / "final_labels.npz", label=label, camera_share=share, photos=photos)
print(f"{name}: {detected.sum()} tracks detected by cameras")
