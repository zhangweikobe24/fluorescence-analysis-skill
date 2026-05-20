"""Segmentation overlays and multi-channel overview figures."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from skimage import color, exposure


def normalize_uint8(image: np.ndarray) -> np.ndarray:
    """Percentile contrast stretch -> uint8."""
    p2, p98 = np.percentile(image, (2, 98))
    stretched = exposure.rescale_intensity(
        image.astype(float), in_range=(p2, p98), out_range=(0.0, 255.0)
    )
    return stretched.astype(np.uint8)


def save_overlay(
    image: np.ndarray,
    labels: np.ndarray,
    output_path: Path,
    title: str = "",
) -> None:
    """Save a 2-panel figure: raw nucleus channel | segmentation overlay."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    norm = normalize_uint8(image)

    axes[0].imshow(norm, cmap="gray")
    axes[0].set_title("Raw (nucleus channel)")
    axes[0].axis("off")

    overlay = color.label2rgb(labels, norm, bg_label=0, alpha=0.35)
    axes[1].imshow(overlay)
    axes[1].set_title(f"Segmentation  -  {int(labels.max())} cells")
    axes[1].axis("off")

    if title:
        fig.suptitle(title, fontsize=10)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_channel_overview(
    channels: dict,
    labels: np.ndarray,
    output_path: Path,
    title: str = "",
) -> None:
    """Save a multi-panel figure: one panel per channel + composite overlay."""
    n = len(channels)
    fig, axes = plt.subplots(1, n + 1, figsize=(5 * (n + 1), 5))
    if n + 1 == 1:
        axes = [axes]

    for ax, (ch_name, ch_img) in zip(axes[:-1], channels.items()):
        ax.imshow(normalize_uint8(ch_img), cmap="gray")
        ax.set_title(ch_name)
        ax.axis("off")

    first_ch = normalize_uint8(list(channels.values())[0])
    overlay = color.label2rgb(labels, first_ch, bg_label=0, alpha=0.35)
    axes[-1].imshow(overlay)
    axes[-1].set_title(f"Overlay  -  {int(labels.max())} cells")
    axes[-1].axis("off")

    if title:
        fig.suptitle(title, fontsize=10)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
