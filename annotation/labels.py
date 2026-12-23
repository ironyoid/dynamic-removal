import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

for folder in sorted((ROOT / "data_samples/dynamic/annotation").glob("new_*")):
    piece, answers = json.load(open(folder / "piece.json")), json.load(open(folder / "answers.json"))
    done = sorted({photo["scan"] for photo in piece["photos"][:answers["boxes_done"] // 4 * 4]})
    if not done:
        print(f"{folder.name}: no moment done yet")
        continue
    data = np.load(folder / "points.npz")
    index = data["index"]
    truth = np.where(data["visible"] & np.isin(data["sweep"], done), 0, 2).astype(np.int8)
    boxes = [box for n, photo in answers["boxes"].items() if int(n) < 4 * len(done) for box in photo]
    for label in (3, 1, 2):
        chosen = [i for box in boxes if box["label"] == label for i in box["points"]]
        truth[np.searchsorted(index, chosen)] = label
    np.savez_compressed(folder / "truth.npz", truth=truth, index=index)
    print(f"{folder.name}: {len(done)} scans, {len(boxes)} boxes")
