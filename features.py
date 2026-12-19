import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates, uniform_filter1d
from scipy.optimize import least_squares
from scipy.signal import fftconvolve

Y, X = np.indices((256, 256))
ANGLES = np.deg2rad(np.arange(360))
RADII = np.arange(15, 124)


def measure(path):
    with Image.open(path) as image:
        red = gaussian_filter(np.asarray(image.convert("RGB"), dtype=float)[:, :, 0], 0.9)
    bright = red > 130
    cy, cx = (Y[bright].mean(), X[bright].mean())
    for step in range(3):
        xx = np.rint(cx + np.cos(ANGLES[:, None]) * RADII).astype(int).clip(0, 255)
        yy = np.rint(cy + np.sin(ANGLES[:, None]) * RADII).astype(int).clip(0, 255)
        mask = bright[yy, xx]
        outer = (RADII * mask).max(1)
        radius = np.median(outer)
        if step < 2:
            delta = (outer - radius).clip(-5, 5)
            cx += 2 * np.mean(delta * np.cos(ANGLES))
            cy += 2 * np.mean(delta * np.sin(ANGLES))
    inner = np.median(RADII[mask.argmax(1)])
    return {"cx": round(cx, 2), "cy": round(cy, 2), "radius": radius, "inner": inner}


def contour_features(path, hint):
    with Image.open(path) as im:
        rgb = np.asarray(im, float)
    angle = np.arange(720) * np.pi / 360
    unit = np.stack([np.cos(angle), np.sin(angle)], axis=1)
    center = np.array([float(hint[k]) for k in ("cx", "cy")])
    radius = np.arange(12, 144, 0.5)
    xy = center + unit[:, None, :] * radius[None, :, None]
    red, blue = [
        map_coordinates(
            gaussian_filter(rgb[:, :, i], 0.85), xy[:, :, ::-1].transpose(2, 0, 1), order=1
        )
        for i in [0, 2]
    ]
    wool = (red > 125) & (blue - red < 25)
    middle = (float(hint["radius"]) + float(hint["inner"])) / 2
    r = np.where(wool, radius, middle).max(1)
    points = center + unit * r[:, None]

    def residual(p):
        return np.linalg.norm(points - p[:2], axis=1) - p[2]

    fit = least_squares(residual, [*center, np.median(r)], loss="soft_l1", f_scale=2).x
    delta = residual(fit)
    smooth = uniform_filter1d(delta, 10, mode="wrap")
    stats = {
        "rms": np.mean(delta**2) ** 0.5,
        "p95": np.percentile(abs(delta), 95),
        "peak": smooth.max(),
        "dent": -smooth.min(),
        "fraction": np.mean(abs(delta) > 4),
        "roughness": np.std(np.diff(delta, append=delta[0])),
        "relative": np.std(delta) / fit[2],
    }
    return list(stats.values())


ANGLE = np.arange(384) * 2 * np.pi / 384
UNIT = np.stack([np.sin(ANGLE), np.cos(ANGLE)])[:, None, :]


def stats(features, key, v):
    for suffix, f in [("mean", np.mean), ("std", np.std), ("min", np.min), ("max", np.max)]:
        features[key + "_" + suffix] = f(v)


def sectors(a):
    return a.reshape(3, 16, 24, 16).mean(axis=(1, 3))


def texture_features(path, h):
    rgb = np.asarray(Image.open(path), dtype=np.float32)
    center = np.array([float(h["cy"]), float(h["cx"])])[:, None, None]
    inner, outer = (float(h["inner"]), float(h["radius"]))
    gray = rgb @ np.array([0.299, 0.587, 0.114], dtype=np.float32)

    def sample(im, r):
        return map_coordinates(im, center + UNIT * r[:, None], order=1)

    r = np.linspace(inner + 6, outer - 6, 48)
    band = sample(gray, r)
    f = {}
    yy, xx = np.mgrid[-7:8, -7:8]
    padded = np.pad(np.pad(band, ((7, 7), (0, 0)), mode="reflect"), ((0, 0), (7, 7)), mode="wrap")
    for wave in (4, 8):
        envelope = np.exp(-(xx**2 + yy**2) / (2 * (0.45 * wave) ** 2))
        envelope /= envelope.sum()
        for j in range(4):
            t = j * np.pi / 4
            z = np.exp(2j * np.pi * (xx * np.cos(t) + yy * np.sin(t)) / wave)
            kernel = envelope * (z - (z * envelope).sum())
            response = abs(fftconvolve(padded, kernel, mode="valid"))
            stats(f, f"gabor_{wave}_{j}", sectors(response))
    return list(f.values())


def dark_sector(path, h):
    red = gaussian_filter(np.asarray(Image.open(path).convert("RGB"), float)[:, :, 0], 0.9)
    dx, dy = (X - h["cx"], Y - h["cy"])
    r = np.hypot(dx, dy)
    wall = (r >= h["inner"]) & (r <= h["radius"])
    sector = ((np.arctan2(dy, dx) + np.pi) * 12 / np.pi).astype(int) % 24
    count = np.bincount(sector[wall], minlength=24)
    hits = np.bincount(sector[wall & (red <= 130)], minlength=24)
    return 100 * (hits / count.clip(1)).max()
