import MinkowskiEngine as ME
import torch
from mapmos.minkunet import CustomMinkUNet14

VOXEL = 0.1


def load_network(weights):
    network = CustomMinkUNet14(in_channels=1, out_channels=1, D=4)
    state = torch.load(weights, map_location="cpu")["state_dict"]
    network.load_state_dict({k.replace("mos.MinkUNet.", ""): v for k, v in state.items()})
    return network.cuda()


def forward(network, batch):
    coordinates, sample, number = batch[:, :5].clone(), batch[:, 0].long(), batch[:, 5]
    coordinates[:, 1:4] /= VOXEL

    zeros = torch.zeros(int(sample.max()) + 1, device=batch.device)
    newest = (zeros - 1e9).scatter_reduce(0, sample, number, "amax")
    oldest = (zeros + 1e9).scatter_reduce(0, sample, number, "amin")
    feature = (1 + (newest[sample] - number) / (newest - oldest).clamp(min=1)[sample]).reshape(-1, 1)
    field = ME.TensorField(features=feature, coordinates=coordinates)
    return network(field.sparse()).slice(field).features.reshape(-1)


def rows(points, time, number, batch=0):
    points = torch.as_tensor(points, dtype=torch.float32, device="cuda")
    column = torch.ones(len(points), 1, device="cuda")
    number = torch.as_tensor(number, dtype=torch.float32, device="cuda").reshape(-1, 1) * column
    return torch.hstack([batch * column, points, time * column, number])
