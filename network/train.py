import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from net import forward, load_network
from split import TRAIN, VALIDATION

ROOT = Path(__file__).resolve().parents[1]
BATCH, RATE, DECAY = 8, 1e-4, 1e-4
EPOCHS = 15
samples = ROOT / "data_samples/dynamic/samples"
out = ROOT / "data_samples/dynamic/training"
out.mkdir(exist_ok=True)


class Samples(Dataset):
    def __init__(self, names, train):
        self.files = sorted(f for n in names for f in samples.glob(f"{n}_*.npz"))
        self.train = train

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        d = np.load(self.files[i])
        points, t, number, label = [torch.from_numpy(d[k].astype(np.float32)) for k in ("points", "time", "number", "label")]
        if self.train:

            centre = points[t == 0][random.randrange(int((t == 0).sum())), :2]
            keep = (points[:, :2] - centre).abs() < torch.tensor([random.gauss(15, 2), random.gauss(15, 2)])
            keep = keep.all(dim=1) & (torch.rand(len(points)) < random.uniform(0.5, 1))
            points, t, number, label = points[keep], t[keep], number[keep], label[keep]
            angle = random.uniform(0, 2 * np.pi)
            c, s = np.cos(angle), np.sin(angle)
            points = points @ torch.tensor([[c, s, 0], [-s, c, 0], [0, 0, 1]], dtype=torch.float32)
            points *= torch.tensor([random.choice([-1, 1]), random.choice([-1, 1]), 1]) * random.uniform(0.95, 1.05)
        return torch.column_stack([points, t, number, label])


def collate(items):
    return torch.cat([torch.column_stack([torch.full((len(x),), float(i)), x]) for i, x in enumerate(items)])


def evaluate(network):
    network.eval()
    tp = fp = fn = 0
    with torch.no_grad():
        for batch in DataLoader(Samples(VALIDATION, train=False), batch_size=1, collate_fn=collate, num_workers=2):
            batch = batch.cuda()
            logit = forward(network, batch[:, :6])
            use = (batch[:, 4] == 0) & (batch[:, 6] != 2)
            moving, truth = logit[use] > 0, batch[use, 6] == 1
            tp += (moving & truth).sum().item()
            fp += (moving & ~truth).sum().item()
            fn += (~moving & truth).sum().item()
            torch.cuda.empty_cache()
    return tp / (tp + fp + fn), tp / max(tp + fp, 1), tp / max(tp + fn, 1)


torch.manual_seed(0)
random.seed(0)
network = load_network(ROOT / "third_party/mapmos_weights/mapmos.ckpt")
loader = DataLoader(Samples(TRAIN, train=True), batch_size=BATCH, shuffle=True,
                    collate_fn=collate, num_workers=4, drop_last=True)
optimizer = torch.optim.Adam(network.parameters(), lr=RATE, weight_decay=DECAY)
print(f"{len(loader.dataset)} training samples, {BATCH} per step, {len(loader)} steps per epoch", flush=True)

iou, precision, recall = evaluate(network)
best = iou
print(f"epoch 0 (pretrained): validation IoU {iou:.3f}, precision {precision:.3f}, recall {recall:.3f}", flush=True)
(out / "log.csv").write_text(f"epoch,loss,iou,precision,recall\n0,,{iou:.4f},{precision:.4f},{recall:.4f}\n")

for epoch in range(1, EPOCHS + 1):
    network.train()
    losses = []
    for batch in loader:
        batch = batch.cuda()
        logit = forward(network, batch[:, :6])
        use = batch[:, 6] != 2
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logit[use], batch[use, 6])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        torch.cuda.empty_cache()
        losses.append(loss.item())
    iou, precision, recall = evaluate(network)
    print(f"epoch {epoch}: loss {np.mean(losses):.4f}, validation IoU {iou:.3f}", flush=True)
    with open(out / "log.csv", "a") as f:
        f.write(f"{epoch},{np.mean(losses):.4f},{iou:.4f},{precision:.4f},{recall:.4f}\n")
    if iou > best:
        best = iou
        state = {"mos.MinkUNet." + k: v.cpu() for k, v in network.state_dict().items()}
        torch.save({"state_dict": state}, out / "best.ckpt")
