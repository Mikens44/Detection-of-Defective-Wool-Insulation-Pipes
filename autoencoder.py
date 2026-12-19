import csv
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

from data import DATA, SEED, Pipes, split_data, splits


class Autoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        for a, b in [(1, 8), (8, 16), (16, 24), (24, 8)]:
            layers.extend([nn.Conv2d(a, b, 4, 2, 1), nn.SiLU()])
        self.encoder = nn.Sequential(*layers)
        layers = []
        for a, b in [(8, 24), (24, 16), (16, 8), (8, 1)]:
            layers.extend(
                [
                    nn.Conv2d(a, 4 * b, 3, padding=1),
                    nn.PixelShuffle(2),
                    nn.SiLU() if b > 1 else nn.Sigmoid(),
                ]
            )
        self.decoder = nn.Sequential(*layers)

    def forward(self, x):
        return self.decoder(self.encoder(x))


def dataset(size=128):
    train, val = split_data(DATA)
    samples = train + val
    images = [
        F.avg_pool2d(x.mean(1, keepdim=True), 256 // size) / 255
        for x, _ in DataLoader(Pipes(samples), 16)
    ]
    return (samples, torch.cat(images), torch.tensor([label for _, label in samples]))


def fit(x, train, val, folder, epochs=150):
    torch.manual_seed(SEED)
    folder.mkdir(exist_ok=True, parents=True)
    net = Autoencoder().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    best = float("inf")
    with (folder / "history.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["epoch", "train_mse", "val_mse"])
        for epoch in range(1, epochs + 1):
            net.train()
            total = 0.0
            for ids in train[torch.randperm(len(train))].split(32):
                target = x[ids]
                if torch.rand(()) < 0.5:
                    target = target.flip(3)
                noisy = (target + 0.025 * torch.randn_like(target)).clamp(0, 1)
                opt.zero_grad(set_to_none=True)
                loss = F.mse_loss(net(noisy), target)
                loss.backward()
                opt.step()
                total += loss.item() * len(ids)
            net.eval()
            with torch.no_grad():
                error = F.mse_loss(net(x[val]), x[val]).item()
            writer.writerow([epoch, total / len(train), error])
            file.flush()
            if error < best:
                best, best_epoch = (error, epoch)
                torch.save(net.state_dict(), folder / "best.pt")
            elif epoch - best_epoch >= 8:
                break
    print(folder, best_epoch, best, flush=True)


def good(ids, y):
    ids = torch.as_tensor(ids)
    return ids[y[ids] == 0]


def train_autoencoder():
    torch.set_num_threads(5)
    samples, x, y = dataset()
    for fold, train, val, _ in splits(samples, y):
        fit(x, good(train, y), good(val, y), Path(f"results/ae_128_150/fold_{fold}"))
