from pathlib import Path

import numpy as np
import torch

from data import SEED, Pipes


@torch.no_grad()
def anomaly_peaks(images, labels, groups, fold):
    from torch.nn.functional import avg_pool2d

    from autoencoder import Autoencoder

    with torch.random.fork_rng(devices=[]):
        net = Autoencoder().eval()
    path = Path(f"results/ae_128_150/fold_{fold}/best.pt")
    net.load_state_dict(torch.load(path, weights_only=True))
    gray = avg_pool2d(images.mean(1, keepdim=True), 2) / 255
    error = torch.cat([(net(x) - x).square() for x in gray.split(32)])
    patches = avg_pool2d(error, 8, stride=4)
    peaks = {}
    for group in sorted(set(groups)):
        ids = torch.tensor([g == group for g in groups])
        std, mean = torch.std_mean(patches[ids & (labels == 0)], dim=0)
        for i in torch.where(ids & (labels == 1))[0].tolist():
            z = (patches[i] - mean) / (std + std.median()).clamp_min(1e-08)
            row, col = divmod(int(z.argmax()), z.shape[-1])
            peaks[i] = (8 * col + 8, 8 * row + 8)
    return peaks


def transform(x, y, seed, groups, peaks):
    rng = np.random.default_rng(seed)
    n, _, h, w = x.shape
    order = rng.permutation(n)
    donor = np.empty(n, dtype=int)
    groups = np.asarray(groups)
    for group in np.unique(groups):
        ids = order[groups[order] == group]
        if len(ids) < 2:
            raise ValueError(group)
        donor[ids] = np.roll(ids, 1)
    view = rng.integers(4, size=n)
    result = torch.empty_like(x)
    targets = y.clone()
    for i, j in enumerate(donor):
        dims = [[], [2], [1], [1, 2]][view[i]]
        image = x[i].clone()
        side = max(1, round(w * np.sqrt(rng.beta(1, 1))))
        left = int(rng.integers(w - side + 1))
        top = int(rng.integers(h - side + 1))
        if peaks is not None and j in peaks:
            cx, cy = peaks[j]
            left = min(max(cx - side // 2, 0), w - side)
            top = min(max(cy - side // 2, 0), h - side)
        area = (slice(None), slice(top, top + side), slice(left, left + side))
        image[area] = x[j][area]
        fraction = side**2 / (h * w)
        targets[i] = (1 - fraction) * y[i] + fraction * y[j]
        result[i] = image.flip(dims)
    return (result, targets)


def guided_cutmix(samples):

    @torch.no_grad()
    def prepare(model, train, fold):
        selected = [samples[i] for i in train]
        images = torch.stack([x for x, _ in Pipes(selected)])
        labels = torch.tensor([y for _, y in selected], dtype=torch.float32)
        groups = [path.name.split("wall_")[0] for path, _ in selected]
        peaks = anomaly_peaks(images, labels, groups, fold)
        pixels, targets = transform(images, labels, SEED + fold, groups, peaks)
        extra = torch.cat(
            [
                model.features(x.contiguous(memory_format=torch.channels_last))
                for x in pixels.split(16)
            ]
        )
        return (extra, targets, torch.Generator().manual_seed(SEED + fold))

    return prepare
