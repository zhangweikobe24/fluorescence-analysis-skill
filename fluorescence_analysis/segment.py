"""Nucleus segmentation: watershed (default), Cellpose, or StarDist."""

import numpy as np
from scipy import ndimage
from skimage import filters, measure, morphology, segmentation
from skimage.feature import peak_local_max


def _filter_by_size(labels: np.ndarray, min_size: int, max_size: int) -> np.ndarray:
    """Zero-out labels whose area is outside [min_size, max_size], then relabel."""
    props = measure.regionprops(labels)
    for prop in props:
        if prop.area < min_size or prop.area > max_size:
            labels[labels == prop.label] = 0
    labels, _, _ = segmentation.relabel_sequential(labels)
    return labels


def segment_watershed(
    image: np.ndarray,
    min_size: int = 100,
    max_size: int = 50000,
    gaussian_sigma: float = 2.0,
    min_distance: int = 10,
) -> np.ndarray:
    """Otsu threshold + distance-transform watershed segmentation (no GPU required)."""
    smoothed = filters.gaussian(image.astype(float), sigma=gaussian_sigma)
    threshold = filters.threshold_otsu(smoothed)
    binary = smoothed > threshold
    binary = morphology.remove_small_objects(binary, min_size=max(1, min_size // 4))
    binary = morphology.remove_small_holes(binary, area_threshold=min_size)

    distance = ndimage.distance_transform_edt(binary)
    coords = peak_local_max(distance, min_distance=min_distance, labels=binary)
    seed_mask = np.zeros(distance.shape, dtype=bool)
    if coords.size:
        seed_mask[tuple(coords.T)] = True
    markers, _ = ndimage.label(seed_mask)
    labels = segmentation.watershed(-distance, markers, mask=binary)

    return _filter_by_size(labels, min_size, max_size)


def segment_cellpose(
    image: np.ndarray,
    min_size: int = 100,
    max_size: int = 50000,
    diameter: float | None = None,
    gpu: bool = False,
) -> np.ndarray:
    """Cellpose 'nuclei' model segmentation.

    Requires: pip install cellpose
    Supports both Cellpose v2 (Cellpose class) and v3+ (CellposeModel class).
    diameter=None lets Cellpose estimate cell size automatically.
    """
    try:
        from cellpose import models
    except ImportError:
        raise ImportError("Cellpose not installed. Run: pip install cellpose")

    img = image.astype(np.float32)

    if hasattr(models, "CellposeModel"):
        try:
            import importlib.metadata as _meta
            from packaging.version import Version
            _ver = Version(_meta.version("cellpose"))
        except Exception:
            _ver = Version("0")

        if _ver >= Version("4.0"):
            # v4+: no model_type, no channels arg; grayscale input only
            model = models.CellposeModel(gpu=gpu)
            result = model.eval(img, diameter=diameter)
        else:
            # v3: model_type and channels still accepted
            model = models.CellposeModel(gpu=gpu, model_type="nuclei")
            result = model.eval(img, diameter=diameter, channels=[0, 0])
        masks = result[0]
    else:
        # v2 legacy
        model = models.Cellpose(gpu=gpu, model_type="nuclei")
        masks = model.eval(img, diameter=diameter, channels=[0, 0])[0]

    return _filter_by_size(masks.astype(int), min_size, max_size)


def segment_stardist(
    image: np.ndarray,
    min_size: int = 100,
    max_size: int = 50000,
    model=None,
) -> np.ndarray:
    """StarDist '2D_versatile_fluo' model segmentation.

    For GPU support on Windows use the stardist-gpu conda env:
        C:/Users/u0995017/.conda/envs/stardist-gpu/python.exe
    Falls back to CPU automatically when GPU libs are absent.
    Automatically tiles large images (>4096 px in either dimension).
    """
    try:
        from csbdeep.utils import normalize
        from stardist.models import StarDist2D
    except ImportError:
        raise ImportError(
            "StarDist not installed. Run: pip install stardist tensorflow"
        )

    if model is None:
        model = StarDist2D.from_pretrained("2D_versatile_fluo")
    img_norm = normalize(image.astype(float), 1, 99.8, axis=(0, 1))

    H, W = image.shape
    n_tiles = None
    if H > 4096 or W > 4096:
        n_y = max(1, (H + 2047) // 2048)
        n_x = max(1, (W + 2047) // 2048)
        n_tiles = (n_y, n_x)
        print(f"    Tiling StarDist inference: {n_y}×{n_x} tiles over {H}×{W} px ...")

    labels, _ = model.predict_instances(img_norm, n_tiles=n_tiles)
    return _filter_by_size(labels.astype(int), min_size, max_size)


# Unified dispatcher — used by run_analysis.py
def segment_nuclei(
    image: np.ndarray,
    method: str = "watershed",
    min_size: int = 100,
    max_size: int = 50000,
    **kwargs,
) -> np.ndarray:
    """Segment nuclei using the specified method.

    Args:
        image: 2-D grayscale array (nucleus channel).
        method: 'watershed' | 'cellpose' | 'stardist'
        min_size: Minimum cell area in pixels.
        max_size: Maximum cell area in pixels.
        **kwargs: Forwarded to the chosen method:
            watershed  -> gaussian_sigma, min_distance
            cellpose   -> diameter, gpu
    """
    method = method.lower()
    if method == "watershed":
        return segment_watershed(image, min_size=min_size, max_size=max_size, **kwargs)
    if method == "cellpose":
        return segment_cellpose(image, min_size=min_size, max_size=max_size, **kwargs)
    if method == "stardist":
        return segment_stardist(image, min_size=min_size, max_size=max_size)
    raise ValueError(f"Unknown segmentation method '{method}'. Choose: watershed, cellpose, stardist")
