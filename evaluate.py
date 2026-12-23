from collections import defaultdict
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent / "data_samples/dynamic"


def predictions(folder, index):
    filters = np.load(folder / "teachers.npz")
    camera = np.load(folder / "final_labels.npz")
    tracks = np.load(folder / "labels.npz")["track"][index]
    seen = (camera["photos"] >= 2) & (camera["camera_share"] > 0.5)
    matched = np.zeros(len(index), dtype=bool)
    tracked = tracks >= 0
    matched[tracked] = seen[tracks[tracked]]
    labels = camera["label"][index]
    feet = np.load(folder / "feet.npz")
    lidar = feet["trained"][index]
    return {
        "DUFOMap": filters["dufo"][index],
        "Normal filter": filters["normals"][index],
        "Original MapMOS": np.load(folder / "mapmos.npz")["belief"][index] > 0,
        "Fine-tuned MapMOS": np.load(folder / "mapmos_trained.npz")["belief"][index] > 0,
        "Filters and tracking": labels == 1,
        "Lidar only": lidar,
        "Camera masks": matched,
        "Lidar and cameras": feet["full"][index],
        "Low points under movers only": lidar | (labels == 3),
    }


def scores(truth, predicted):
    tp = np.count_nonzero(truth & predicted)
    fp = np.count_nonzero(~truth & predicted)
    fn = np.count_nonzero(truth & ~predicted)
    return tp / max(tp + fp, 1), tp / max(tp + fn, 1), tp / max(tp + fp + fn, 1)


labels = []
methods = defaultdict(list)
for path in sorted((DATA / "annotation").glob("new_*/truth.npz")):
    clip = np.load(path)
    name = path.parent.name.removeprefix("new_").rsplit("_", 1)[0]
    use = clip["truth"] != 2
    labels.append(clip["truth"][use])
    for method, points in predictions(DATA / name, clip["index"][use]).items():
        methods[method].append(points)

truth = np.concatenate(labels)
moving_test = truth != 3
print(f"{'Method':30}{'Moving only (%)':>21}{'All objects (%)':>21}")
print(" " * 30 + "      P      R    IoU" * 2)
for method, clips in methods.items():
    predicted = np.concatenate(clips)
    moving = scores(truth[moving_test] == 1, predicted[moving_test])
    full = scores(truth > 0, predicted)
    print(f"{method:30}" + "".join(f"{p * 100:7.1f}" for p in moving + full))
