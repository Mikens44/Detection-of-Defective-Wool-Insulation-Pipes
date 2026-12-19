import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


def blur(x, sigma, radius):
    g = torch.arange(-radius, radius + 1).float()
    g = (-0.5 * (g / sigma) ** 2).softmax(0)
    x = torch.cat((x[..., :radius].flip(3), x, x[..., -radius:].flip(3)), 3)
    x = torch.cat((x[:, :, :radius].flip(2), x, x[:, :, -radius:].flip(2)), 2)
    return F.conv2d(x, (g[:, None] * g)[None, None])


def median360(x):
    return x.topk(181, dim=1).values[:, 179:].mean(1, keepdim=True)


def center(x, with_radii=False):
    bright = (blur(x[:, :1], 0.9, 4) > 130).float().flatten(1)
    axis = torch.arange(256).float()
    mass = bright.sum(1, keepdim=True).clamp_min(1)
    cx = (bright * axis.repeat(256)).sum(1, keepdim=True) / mass
    cy = (bright * axis.repeat_interleave(256)).sum(1, keepdim=True) / mass
    a = torch.arange(360).double() * np.pi / 180
    u, v = (a.cos().float(), a.sin().float())
    rad = torch.arange(15, 124).float()
    for step in range(3 if with_radii else 2):
        ix = (cx[:, :, None] + u[:, None] * rad).round().clamp(0, 255)
        iy = (cy[:, :, None] + v[:, None] * rad).round().clamp(0, 255)
        points = torch.gather(bright, 1, (256 * iy + ix).long().flatten(1)).reshape(-1, 360, 109)
        outer = (points * rad).amax(2)
        if step == 2:
            inner = points.argmax(2).float() + 15
            return (
                (cx * 100).round() / 100,
                (cy * 100).round() / 100,
                median360(inner),
                median360(outer),
            )
        d = (outer - median360(outer)).clamp(-5, 5)
        cx = cx + 2 * (d * u).mean(1, keepdim=True)
        cy = cy + 2 * (d * v).mean(1, keepdim=True)
    return ((cx * 100).round() / 100, (cy * 100).round() / 100)


def avg(x, n):
    padded = torch.cat([x[:, -n // 2 :], x, x[:, : n // 2 - 1]], 1)
    return F.avg_pool1d(padded[:, None], n, 1)[:, 0]


class Contour(nn.Module):
    def forward(self, x):
        cx, cy = center(x)
        angle = torch.arange(720).double() * np.pi / 360
        u, v = (angle.cos().float(), angle.sin().float())
        radii = torch.arange(12, 144, 0.5)
        gx = cx[:, :, None] + u[:, None] * radii
        gy = cy[:, :, None] + v[:, None] * radii
        grid = torch.stack((gx, gy), 3) / 127.5 - 1
        color = torch.cat((blur(x[:, :1], 0.85, 3), blur(x[:, 2:3], 0.85, 3)), 1)
        rgb = F.grid_sample(color, grid, align_corners=True)
        red, blue = (rgb[:, 0], rgb[:, 1])
        valid = (gx >= 0) & (gy >= 0) & (gx <= 255) & (gy <= 255)
        r = (radii * ((red > 125) & (blue - red < 25) & valid).float()).amax(2)
        radius = r.topk(361, dim=1).values[:, 359:].mean(1, keepdim=True).clamp_min(1)
        r = torch.where(r < 12, radius, r)
        px, py = (r * u, r * v)
        dx, dy = (torch.zeros_like(cx), torch.zeros_like(cy))
        for _ in range(20):
            xx, yy = (px - dx, py - dy)
            norm = (xx**2 + yy**2).clamp_min(1e-08).sqrt()
            d = norm - radius
            w = (1 + (d / 2) ** 2).rsqrt()
            step = w * d / w.mean(1, keepdim=True)
            dx = dx + 1.6 * (step * xx / norm).mean(1, keepdim=True)
            dy = dy + 1.6 * (step * yy / norm).mean(1, keepdim=True)
            radius = radius + step.mean(1, keepdim=True)
        d = ((px - dx) ** 2 + (py - dy) ** 2).sqrt() - radius
        smooth = avg(d, 10)
        peaks = d.abs().topk(37, dim=1).values
        diff = torch.cat((d[:, 1:], d[:, :1]), 1) - d
        return (
            torch.stack(
                [
                    d.square().mean(1).sqrt(),
                    0.05 * peaks[:, 35] + 0.95 * peaks[:, 36],
                    smooth.amax(1),
                    -smooth.amin(1),
                    (d.abs() > 4).float().mean(1),
                    diff.square().mean(1).sqrt(),
                    d.std(1, unbiased=False) / radius[:, 0].clamp_min(1),
                ],
                1,
            ),
            d,
        )


class Gabor(torch.nn.Module):
    def __init__(self):
        super().__init__()
        yy, xx = np.mgrid[-7:8, -7:8]
        filters = []
        for wave in (4, 8):
            envelope = np.exp(-(xx**2 + yy**2) / (2 * (0.45 * wave) ** 2))
            envelope /= envelope.sum()
            for j in range(4):
                t = j * np.pi / 4
                z = np.exp(2j * np.pi * (xx * np.cos(t) + yy * np.sin(t)) / wave)
                kernel = envelope * (z - (z * envelope).sum())
                filters.extend([kernel.real, kernel.imag])
        self.register_buffer(
            "bank", torch.tensor(np.stack(filters), dtype=torch.float32)[:, None].flip((2, 3))
        )
        self.register_buffer("luma", torch.tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1))

    def forward(self, x):
        cx, cy, inner, outer = center(x, with_radii=True)
        r = inner + 6 + (outer - inner - 12) * torch.linspace(0, 1, 48)
        angle = torch.arange(384).double() * 2 * np.pi / 384
        gx = cx[:, :, None] + r[:, :, None] * angle.cos().float()
        gy = cy[:, :, None] + r[:, :, None] * angle.sin().float()
        grid = torch.stack((gx, gy), 3) / 127.5 - 1
        band = F.grid_sample((x * self.luma).sum(1, keepdim=True), grid, align_corners=True)
        band = torch.cat((band[:, :, 1:8].flip(2), band, band[:, :, -8:-1].flip(2)), 2)
        band = torch.cat((band[:, :, :, -7:], band, band[:, :, :, :7]), 3)
        response = F.conv2d(band, self.bank).reshape(-1, 8, 2, 48, 384)
        modulus = response.square().sum(2).sqrt()
        sectors = F.avg_pool2d(modulus, 16).flatten(2)
        return torch.stack(
            [sectors.mean(2), sectors.std(2, unbiased=False), sectors.amin(2), sectors.amax(2)], 2
        ).flatten(1)


class DarkSector(torch.nn.Module):
    def forward(self, x):
        cx, cy, inner, outer = center(x, with_radii=True)
        axis = torch.arange(256, dtype=torch.float32)
        dx = axis[None, None, :] - cx[:, :, None]
        dy = axis[None, :, None] - cy[:, :, None]
        r2 = dx.square() + dy.square()
        wall = (r2 >= inner[:, :, None].square()) & (r2 <= outer[:, :, None].square())
        dark = blur(x[:, :1], 0.9, 4)[:, 0] <= 130
        angle = torch.atan2(dy, dx)
        ids = ((angle + np.pi) * 12 / np.pi).long().remainder(24).flatten(1)

        def count(mask):
            zeros = x.new_zeros((x.shape[0], 24))
            return zeros.scatter_add(1, ids, mask.flatten(1).float())

        fraction = 100 * count(wall & dark) / count(wall).clamp_min(1)
        return fraction.amax(1)
