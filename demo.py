import numpy as np
import torch

from layers import Contour, DarkSector


def examples():
    y, x = np.indices((256, 256)) - 128
    radius = np.hypot(x, y)
    angle = np.arctan2(y, x)
    outer = 99 + 0.6 * np.sin(angle * 9)
    dent = 18 * np.exp(-((angle + 0.65) / 0.12) ** 2)
    gap = (abs(radius - 76) < 6) & (angle > 0.54) & (angle < 0.77)
    ring = (radius >= 46) & (radius <= outer)
    grain = np.random.default_rng(42).normal(0, 9, radius.shape)
    wool = 204 + grain + 10 * np.sin(radius * 1.6 + np.sin(angle * 6))
    masks = [ring, ring & (radius <= outer - dent), ring & ~gap]
    return np.stack([np.where(mask, wool, 29) for mask in masks]).astype(np.float32)


def measure(images):
    batch = torch.from_numpy(images[:, None]).repeat(1, 3, 1, 1)
    contour, _ = Contour()(batch)
    return contour[:, 3].numpy(), DarkSector()(batch).numpy()


def plot(images, dents, dark):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(10, 4), facecolor="#102535")
    for i, (ax, label) in enumerate(zip(axes, ["Reference", "Edge dent", "Internal gap"])):
        ax.imshow(images[i], cmap="gray", vmin=0, vmax=255)
        ax.set_axis_off()
        ax.set_title(label, color="white", fontsize=15, pad=12, weight="bold")
        ax.text(0.5, -0.10, f"Max dent  {dents[i]:.1f} px", transform=ax.transAxes,
                color="#7be2ce", ha="center", fontsize=12)
        ax.text(0.5, -0.20, f"Darkest sector  {dark[i]:.1f}%", transform=ax.transAxes,
                color="white", ha="center", fontsize=12)
    fig.subplots_adjust(left=0.03, right=0.97, top=0.85, bottom=0.21, wspace=0.08)
    fig.savefig("docs/demo.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--plot", action="store_true", help="Save the figure to docs/demo.png")
    args = parser.parse_args()
    images = examples()
    dents, dark = measure(images)
    for i, name in enumerate(["Reference", "Edge dent", "Internal gap"]):
        print(f"{name:14} max dent {dents[i]:5.1f} px   darkest sector {dark[i]:5.1f}%")
    if args.plot:
        plot(images, dents, dark)
