"""
End-to-end fluorescence image analysis pipeline.

Usage:
    python -m fluorescence_analysis.run_analysis \
        --images path/to/images/ \
        --nucleus-channel 0 \
        --quantify-channels 0 1 2 \
        --colocalize 1 2 \
        --output results/
"""

# On Windows, conda CUDA DLLs sit in <env>/Library/bin and are NOT on PATH
# when calling python.exe directly (without `conda activate`).
# os.add_dll_directory must be called before any TF/torch import.
import os
import sys

if sys.platform == "win32" and hasattr(os, "add_dll_directory"):
    _env_lib_bin = os.path.join(os.path.dirname(os.path.dirname(sys.executable)), "Library", "bin")
    if os.path.isdir(_env_lib_bin):
        os.add_dll_directory(_env_lib_bin)

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .colocalize import analyze_colocalization
from .measure import measure_cells
from .segment import segment_nuclei
from .visualize import save_channel_overview, save_overlay

_IMAGE_EXTENSIONS = {".tif", ".tiff", ".png", ".jpg", ".jpeg", ".nd2", ".czi", ".lif"}
_LARGE_IMAGE_THRESHOLD = 8_000_000  # pixels; above this, auto-enable tissue detection + tiling
_TILE_SIZE = 4096               # spatial tile size for large-image processing
_TILE_EDGE_MARGIN = 10          # px from tile edge — cells within this are discarded (cut cells)


def _sanitize(name: str) -> str:
    """Turn a channel name into a safe column prefix (e.g. 'PDL1 (Opal 520)' -> 'PDL1')."""
    import re
    # Strip parenthetical suffix like " (Opal 520)"
    name = re.sub(r"\s*\(.*?\)", "", name).strip()
    # Replace remaining non-alphanumeric chars with underscores
    name = re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_")
    return name or "ch"


def get_channel_names(path: Path, n_channels: int, scene: int = 0) -> list[str]:
    """Return a sanitized channel name for each index, falling back to 'ch<N>'."""
    import re

    # 1. PerkinElmer QPTIFF: each page has its own XML description with <Name>
    try:
        import tifffile
        with tifffile.TiffFile(str(path)) as t:
            pages = list(t.series[0].pages)
            if len(pages) >= n_channels:
                names = []
                for page in pages[:n_channels]:
                    desc = getattr(page, "description", "") or ""
                    m = re.search(r"<Name>(.*?)</Name>", desc)
                    names.append(_sanitize(m.group(1)) if m else None)
                if any(n for n in names):
                    # Deduplicate: append index if name already used
                    seen: dict[str, int] = {}
                    result = []
                    for i, n in enumerate(names):
                        n = n or f"ch{i}"
                        if n in seen:
                            seen[n] += 1
                            result.append(f"{n}_{seen[n]}")
                        else:
                            seen[n] = 0
                            result.append(n)
                    return result
    except Exception:
        pass

    # 2. aicsimageio channel_names attribute
    try:
        from aicsimageio import AICSImage
        img = AICSImage(str(path))
        img.set_scene(scene)
        raw = img.channel_names
        if raw and len(raw) >= n_channels:
            return [_sanitize(n) or f"ch{i}" for i, n in enumerate(raw[:n_channels])]
    except Exception:
        pass

    # 3. Fallback
    return [f"ch{i}" for i in range(n_channels)]


def get_image_shape(path: Path, scene: int = 0) -> tuple[int, int, int]:
    """Return (C, H, W) without loading pixel data. Returns (0, 0, 0) on failure."""
    try:
        from aicsimageio import AICSImage
        img = AICSImage(str(path))
        img.set_scene(scene)
        d = img.get_image_dask_data("CYX", T=0, Z=0)
        return d.shape  # (C, H, W)
    except Exception:
        return (0, 0, 0)


def _get_nucleus_index_from_metadata(
    path: Path, scene: int, nucleus_marker: str, fallback: int
) -> int:
    """Resolve nucleus channel index from file metadata without loading pixels."""
    try:
        from aicsimageio import AICSImage
        img = AICSImage(str(path))
        img.set_scene(scene)
        raw = img.channel_names
        if raw:
            names = [_sanitize(n) for n in raw]
            return _find_nucleus_channel(names, nucleus_marker, fallback)
    except Exception:
        pass
    return fallback


def detect_tissue_bbox(
    path: Path,
    scene: int,
    nucleus_idx: int,
    scale_factor: float = 0.025,
    pad_px: int = 512,
) -> tuple[int, int, int, int] | None:
    """Detect tissue at low resolution; return full-res bounding box (y0, x0, y1, x1).

    Uses aicspylibczi read_mosaic() to read a natively downsampled thumbnail
    (scale_factor=0.025 → ~2.5% of full resolution) without loading the whole image.
    Falls back to dask slicing for non-CZI formats.
    Returns None if tissue detection fails or finds no foreground.
    """
    from skimage import filters, morphology

    # --- CZI fast path: read_mosaic at low scale ---
    if path.suffix.lower() == ".czi":
        try:
            import aicspylibczi
            czi = aicspylibczi.CziFile(str(path))
            print(f"  Tissue detection: reading mosaic thumbnail at {scale_factor*100:.1f}% scale ...")
            # read_mosaic returns (C, Y, X) numpy array when C is specified
            thumb_raw = czi.read_mosaic(C=nucleus_idx, scale_factor=scale_factor)
            thumb = thumb_raw[0].astype(float) if thumb_raw.ndim == 3 else thumb_raw.astype(float)
            # Get full-res dimensions from metadata
            bbox_meta = czi.get_mosaic_bounding_box()
            H = bbox_meta.h
            W = bbox_meta.w
            downsample = round(1.0 / scale_factor)
        except Exception as exc:
            print(f"  CZI mosaic read failed ({exc}), trying dask fallback ...")
            thumb = None

        if thumb is not None:
            thresh = filters.threshold_otsu(thumb)
            mask = thumb > thresh
            mask = morphology.remove_small_objects(mask, min_size=10)
            mask = morphology.binary_closing(mask, morphology.disk(5))
            if not mask.any():
                print("  Warning: tissue detection found no foreground — using full image")
                return None
            rows = np.where(mask.any(axis=1))[0]
            cols = np.where(mask.any(axis=0))[0]
            y0 = max(0, int(rows[0] * downsample) - pad_px)
            y1 = min(H, int(rows[-1] * downsample) + pad_px)
            x0 = max(0, int(cols[0] * downsample) - pad_px)
            x1 = min(W, int(cols[-1] * downsample) + pad_px)
            frac = (y1 - y0) * (x1 - x0) / (H * W) * 100
            print(f"  Tissue bbox: y={y0}:{y1}, x={x0}:{x1}  ({y1-y0}×{x1-x0} px, {frac:.1f}% of slide)")
            return y0, x0, y1, x1

    # --- Generic fallback: dask slicing (loads full image for some formats) ---
    try:
        from aicsimageio import AICSImage
        downsample = round(1.0 / scale_factor)
        img = AICSImage(str(path))
        img.set_scene(scene)
        dask_data = img.get_image_dask_data("CYX", T=0, Z=0)
        _C, H, W = dask_data.shape
        print(f"  Tissue detection: downsampling nucleus channel {nucleus_idx} by {downsample}× ...")
        thumb = dask_data[nucleus_idx, ::downsample, ::downsample].compute().astype(float)
        thresh = filters.threshold_otsu(thumb)
        mask = thumb > thresh
        mask = morphology.remove_small_objects(mask, min_size=10)
        mask = morphology.binary_closing(mask, morphology.disk(5))
        if not mask.any():
            print("  Warning: tissue detection found no foreground — using full image")
            return None
        rows = np.where(mask.any(axis=1))[0]
        cols = np.where(mask.any(axis=0))[0]
        y0 = max(0, int(rows[0] * downsample) - pad_px)
        y1 = min(H, int(rows[-1] * downsample) + pad_px)
        x0 = max(0, int(cols[0] * downsample) - pad_px)
        x1 = min(W, int(cols[-1] * downsample) + pad_px)
        frac = (y1 - y0) * (x1 - x0) / (H * W) * 100
        print(f"  Tissue bbox: y={y0}:{y1}, x={x0}:{x1}  ({y1-y0}×{x1-x0} px, {frac:.1f}% of slide)")
        return y0, x0, y1, x1
    except Exception as exc:
        print(f"  Warning: tissue detection failed ({exc}) — using full image")
        return None


def load_image(
    path: Path,
    scene: int = 0,
    bbox: tuple[int, int, int, int] | None = None,
) -> np.ndarray:
    """Load image as (C, Y, X) array.

    bbox=(y0, x0, y1, x1): load only that spatial region (uses dask lazy loading).
    Tries aicsimageio first (handles ND2, CZI, LIF, TIFF), falls back to tifffile,
    then imageio for common raster formats.
    """
    try:
        from aicsimageio import AICSImage

        img = AICSImage(str(path))
        img.set_scene(scene)
        if bbox is not None:
            y0, x0, y1, x1 = bbox
            dask_data = img.get_image_dask_data("CYX", T=0, Z=0)
            data = dask_data[:, y0:y1, x0:x1].compute()
        else:
            data = img.get_image_data("CYX", T=0, Z=0)
        return data
    except Exception:
        pass

    try:
        import tifffile

        data = tifffile.imread(str(path))
    except Exception:
        import imageio

        data = np.array(imageio.imread(str(path)))

    if data.ndim == 2:
        return data[np.newaxis]
    if data.ndim == 3:
        # Disambiguate (C, Y, X) vs (Y, X, C): assume last axis is channels if <= 8
        if data.shape[-1] <= 8 and data.shape[0] > 8:
            return data.transpose(2, 0, 1)
        return data
    raise ValueError(f"Unsupported image shape {data.shape} for {path}")


def find_images(directory: Path) -> list[Path]:
    return sorted(
        p for p in directory.rglob("*") if p.suffix.lower() in _IMAGE_EXTENSIONS
    )


def _find_nucleus_channel(names: list[str], marker: str, fallback: int) -> int:
    """Return the index of the channel whose name contains `marker` (case-insensitive).
    Falls back to `fallback` index if no match is found.
    """
    marker_lower = marker.lower()
    for i, n in enumerate(names):
        if marker_lower in n.lower():
            return i
    return fallback


def _iter_tissue_tiles(
    y0: int, x0: int, y1: int, x1: int, tile_size: int = _TILE_SIZE
):
    """Yield (ty0, tx0, ty1, tx1) non-overlapping tile coords within the tissue bbox."""
    for ty in range(y0, y1, tile_size):
        for tx in range(x0, x1, tile_size):
            yield ty, tx, min(ty + tile_size, y1), min(tx + tile_size, x1)


def _compute_norm_params(
    path: Path, scene: int, nucleus_idx: int, scale_factor: float = 0.025
) -> tuple[float, float]:
    """Estimate normalization percentiles (p1, p99.8) from a low-res thumbnail.

    Returns (lo, hi) suitable for (img - lo) / (hi - lo) normalization.
    """
    try:
        import aicspylibczi
        czi = aicspylibczi.CziFile(str(path))
        thumb = czi.read_mosaic(C=nucleus_idx, scale_factor=scale_factor)[0].astype(float)
        lo = float(np.percentile(thumb, 1))
        hi = float(np.percentile(thumb, 99.8))
        return lo, hi
    except Exception:
        return 0.0, 1.0


def _read_czi_tile(
    czi, bb, ty0: int, tx0: int, ty1: int, tx1: int, channel: int
) -> np.ndarray:
    """Load a single (H, W) tile from an open CziFile using physical coords."""
    region = (bb.x + tx0, bb.y + ty0, tx1 - tx0, ty1 - ty0)
    raw = czi.read_mosaic(region=region, C=channel, scale_factor=1.0)
    return raw[0]  # (1, H, W) -> (H, W)


def process_image_tiled(
    image_path: Path,
    nucleus_channel: int,
    nucleus_marker: str,
    quantify_channels: list[int] | None,
    output_dir: Path,
    min_cell_size: int,
    max_cell_size: int,
    segmentation_method: str,
    cellpose_diameter: float | None,
    cellpose_gpu: bool,
    scene: int,
    output_stem: str,
    tissue_bbox: tuple[int, int, int, int],
    all_names: list[str],
    nucleus_idx: int,
    total_H: int,
    total_W: int,
) -> pd.DataFrame:
    """Process a large CZI image tile-by-tile, loading one tile at a time.

    Avoids loading the full image into RAM. Each tile is loaded, segmented,
    and measured independently. Cells within _TILE_EDGE_MARGIN px of a
    non-edge tile boundary are discarded to prevent double-counting cut cells.
    """
    import aicspylibczi
    from skimage import measure as sk_measure, segmentation as sk_seg

    y0, x0, y1, x1 = tissue_bbox
    czi = aicspylibczi.CziFile(str(image_path))
    bb = czi.get_mosaic_bounding_box()

    if quantify_channels is None:
        quantify_channels = list(range(len(all_names)))

    tiles = list(_iter_tissue_tiles(y0, x0, y1, x1))
    print(f"  Tiled processing: {len(tiles)} tiles, tile size {_TILE_SIZE}px ...")

    # Pre-compute normalization params from thumbnail (avoid loading full image)
    norm_lo, norm_hi = _compute_norm_params(image_path, scene, nucleus_idx)
    norm_range = max(norm_hi - norm_lo, 1e-8)
    print(f"  Normalization: [{norm_lo:.1f}, {norm_hi:.1f}]")

    # Load StarDist model once (avoid reloading per tile)
    stardist_model = None
    if segmentation_method == "stardist":
        from stardist.models import StarDist2D
        stardist_model = StarDist2D.from_pretrained("2D_versatile_fluo")
        print("  StarDist model loaded.")

    all_cell_dfs: list[pd.DataFrame] = []
    total_cells = 0

    for tile_idx, (ty0, tx0, ty1, tx1) in enumerate(tiles):
        th, tw = ty1 - ty0, tx1 - tx0
        if th < 32 or tw < 32:
            continue

        # Load nucleus channel tile
        nuc_tile = _read_czi_tile(czi, bb, ty0, tx0, ty1, tx1, nucleus_idx).astype(float)

        # Skip blank tiles
        if nuc_tile.max() == 0:
            continue

        # Normalize
        nuc_norm = np.clip((nuc_tile - norm_lo) / norm_range, 0, 1).astype(np.float32)

        # Segment
        if segmentation_method == "stardist":
            from .segment import segment_stardist
            labels = segment_stardist(nuc_tile, min_size=min_cell_size, max_size=max_cell_size, model=stardist_model)
        elif segmentation_method == "cellpose":
            from .segment import segment_cellpose
            labels = segment_cellpose(nuc_tile, min_size=min_cell_size, max_size=max_cell_size,
                                      diameter=cellpose_diameter, gpu=cellpose_gpu)
        else:
            from .segment import segment_watershed
            labels = segment_watershed(nuc_tile, min_size=min_cell_size, max_size=max_cell_size)

        if labels.max() == 0:
            continue

        # Discard cells near non-edge tile boundaries (cut cells)
        is_top = ty0 == y0
        is_bot = ty1 == y1
        is_lft = tx0 == x0
        is_rgt = tx1 == x1
        m = _TILE_EDGE_MARGIN
        valid = {
            p.label for p in sk_measure.regionprops(labels)
            if (p.centroid[0] >= m or is_top)
            and (p.centroid[0] <= th - m or is_bot)
            and (p.centroid[1] >= m or is_lft)
            and (p.centroid[1] <= tw - m or is_rgt)
        }
        if not valid:
            continue
        mask = np.isin(labels, list(valid))
        labels[~mask] = 0
        labels, _, _ = sk_seg.relabel_sequential(labels)

        # Load all quantify channels for this tile
        channels: dict[str, np.ndarray] = {}
        for ci in quantify_channels:
            channels[all_names[ci]] = _read_czi_tile(czi, bb, ty0, tx0, ty1, tx1, ci).astype(float)

        # Measure
        cell_df = measure_cells(labels, channels)
        cell_df["centroid_y"] += ty0
        cell_df["centroid_x"] += tx0
        total_cells += len(cell_df)
        all_cell_dfs.append(cell_df)

        if (tile_idx + 1) % 100 == 0 or tile_idx == 0:
            print(f"  [{tile_idx+1}/{len(tiles)}] cumulative cells: {total_cells}")

    if not all_cell_dfs:
        return pd.DataFrame()

    result = pd.concat(all_cell_dfs, ignore_index=True)
    result["label"] = range(1, len(result) + 1)
    print(f"  Done. Total cells: {len(result)}")

    # Save low-res DAPI overview instead of a full-res overlay
    overlay_dir = output_dir / "overlays"
    overlay_dir.mkdir(parents=True, exist_ok=True)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        thumb = czi.read_mosaic(C=nucleus_idx, scale_factor=0.025)[0]
        fig, ax = plt.subplots(figsize=(12, 8))
        ax.imshow(thumb, cmap="gray")
        ax.set_title(f"{output_stem}  |  {len(result):,} cells (StarDist, tiled)")
        ax.axis("off")
        fig.savefig(overlay_dir / f"{output_stem}_overview.png", dpi=100, bbox_inches="tight")
        plt.close(fig)
    except Exception as e:
        print(f"  Warning: overview PNG failed ({e})")

    return result


def process_image(
    image_path: Path,
    nucleus_channel: int,
    nucleus_marker: str,
    quantify_channels: list[int] | None,
    colocalize_pairs: list[tuple[int, int]],
    output_dir: Path,
    min_cell_size: int,
    max_cell_size: int,
    segmentation_method: str = "watershed",
    cellpose_diameter: float | None = None,
    cellpose_gpu: bool = False,
    scene: int = 0,
    output_stem: str | None = None,
) -> tuple[pd.DataFrame, list[dict]]:
    stem = output_stem or image_path.stem

    # For large CZI images: use per-tile processing to avoid loading full image
    _C, H, W = get_image_shape(image_path, scene)
    if H * W > _LARGE_IMAGE_THRESHOLD and image_path.suffix.lower() == ".czi":
        nucleus_idx_hint = _get_nucleus_index_from_metadata(
            image_path, scene, nucleus_marker, nucleus_channel
        )
        tissue_bbox = detect_tissue_bbox(image_path, scene, nucleus_idx_hint)
        if tissue_bbox is None:
            tissue_bbox = (0, 0, H, W)

        # Get channel names from metadata (no pixel load needed)
        all_names = get_channel_names(image_path, _C, scene=scene)
        nucleus_idx = _find_nucleus_channel(all_names, nucleus_marker, nucleus_channel)

        q_channels = list(range(_C)) if quantify_channels is None else [i for i in quantify_channels if i < _C]

        cell_df = process_image_tiled(
            image_path=image_path,
            nucleus_channel=nucleus_channel,
            nucleus_marker=nucleus_marker,
            quantify_channels=q_channels,
            output_dir=output_dir,
            min_cell_size=min_cell_size,
            max_cell_size=max_cell_size,
            segmentation_method=segmentation_method,
            cellpose_diameter=cellpose_diameter,
            cellpose_gpu=cellpose_gpu,
            scene=scene,
            output_stem=stem,
            tissue_bbox=tissue_bbox,
            all_names=all_names,
            nucleus_idx=nucleus_idx,
            total_H=H,
            total_W=W,
        )
        cell_df.insert(0, "image", stem)
        return cell_df, []

    # --- Small image path: load fully into memory ---
    print(f"  Loading {image_path.name} ...")
    data = load_image(image_path, scene=scene)  # (C, Y, X)
    n_ch = data.shape[0]

    all_names = get_channel_names(image_path, n_ch, scene=scene)

    # Resolve nucleus channel: name-search first, index fallback
    nucleus_idx = _find_nucleus_channel(all_names, nucleus_marker, nucleus_channel)
    nucleus_name = all_names[nucleus_idx]

    # Clamp quantify_channels to channels that actually exist in this image
    if quantify_channels is None:
        quantify_channels = list(range(n_ch))
    else:
        skipped = [i for i in quantify_channels if i >= n_ch]
        if skipped:
            print(f"  Warning: channel indices {skipped} out of range (image has {n_ch} channels) -- skipping")
        quantify_channels = [i for i in quantify_channels if i < n_ch]

    nucleus_img = data[nucleus_idx].astype(float)
    print(f"  Segmenting nuclei (channel {nucleus_idx}: {nucleus_name}, method: {segmentation_method}) ...")
    seg_kwargs = {}
    if segmentation_method == "cellpose":
        seg_kwargs = {"diameter": cellpose_diameter, "gpu": cellpose_gpu}
    labels = segment_nuclei(
        nucleus_img,
        method=segmentation_method,
        min_size=min_cell_size,
        max_size=max_cell_size,
        **seg_kwargs,
    )
    print(f"  Detected {int(labels.max())} cells.")

    channels = {all_names[i]: data[i].astype(float) for i in quantify_channels}

    print("  Measuring cell features ...")
    cell_df = measure_cells(labels, channels)
    cell_df.insert(0, "image", stem)

    coloc_results: list[dict] = []
    if colocalize_pairs:
        print("  Computing colocalization ...")
        named_pairs = [(all_names[a], all_names[b]) for a, b in colocalize_pairs]
        coloc_results = analyze_colocalization(channels, labels, named_pairs)
        for r in coloc_results:
            r["image"] = stem

    overlay_dir = output_dir / "overlays"
    overlay_dir.mkdir(parents=True, exist_ok=True)
    save_overlay(
        nucleus_img,
        labels,
        overlay_dir / f"{stem}_overlay.png",
        title=stem,
    )
    if len(channels) > 1:
        save_channel_overview(
            channels,
            labels,
            overlay_dir / f"{stem}_channels.png",
            title=stem,
        )

    return cell_df, coloc_results


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="End-to-end fluorescence image analysis pipeline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--images",
        nargs="+",
        required=True,
        help="Image file(s) or directory containing images",
    )
    parser.add_argument(
        "--nucleus-channel",
        type=int,
        default=0,
        help="0-indexed channel for nucleus/DAPI segmentation (used as fallback if --nucleus-marker not found)",
    )
    parser.add_argument(
        "--nucleus-marker",
        type=str,
        default="DAPI",
        help="Channel name substring to search for the nucleus channel (case-insensitive, default: DAPI)",
    )
    parser.add_argument(
        "--quantify-channels",
        nargs="+",
        type=int,
        default=None,
        help="Channel indices to measure intensity for (default: all)",
    )
    parser.add_argument(
        "--colocalize",
        nargs="+",
        type=int,
        default=None,
        help="Channel index pairs for colocalization, e.g. --colocalize 1 2",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results"),
        help="Output directory",
    )
    parser.add_argument("--min-cell-size", type=int, default=100)
    parser.add_argument("--max-cell-size", type=int, default=50000)
    parser.add_argument(
        "--segmentation",
        choices=["watershed", "cellpose", "stardist"],
        default="watershed",
        help="Segmentation method (default: watershed)",
    )
    parser.add_argument(
        "--cellpose-diameter",
        type=float,
        default=None,
        help="Expected nucleus diameter in pixels for Cellpose (default: auto-estimate)",
    )
    parser.add_argument(
        "--cellpose-gpu",
        action="store_true",
        default=False,
        help="Use GPU for Cellpose inference",
    )
    args = parser.parse_args(argv)

    image_paths: list[Path] = []
    for item in args.images:
        p = Path(item)
        if p.is_dir():
            found = find_images(p)
            if not found:
                print(f"Warning: no images found in {p}")
            image_paths.extend(found)
        elif p.is_file():
            image_paths.append(p)
        else:
            print(f"Warning: {p} not found -- skipping")

    if not image_paths:
        print("No images found. Exiting.")
        sys.exit(1)

    # Expand multi-scene files (e.g. CZI with multiple positions)
    scene_items: list[tuple[Path, int, str]] = []  # (path, scene_index, scene_name)
    for img_path in image_paths:
        try:
            from aicsimageio import AICSImage
            img = AICSImage(str(img_path))
            scenes = list(img.scenes)
            if len(scenes) > 1:
                print(f"  {img_path.name}: {len(scenes)} scenes detected")
                for i, sname in enumerate(scenes):
                    scene_items.append((img_path, i, sname))
            else:
                scene_items.append((img_path, 0, ""))
        except Exception:
            scene_items.append((img_path, 0, ""))

    print(f"Processing {len(scene_items)} scene(s) across {len(image_paths)} image file(s). Output -> {args.output}")
    args.output.mkdir(parents=True, exist_ok=True)

    colocalize_pairs: list[tuple[int, int]] = []
    if args.colocalize:
        it = iter(args.colocalize)
        colocalize_pairs = list(zip(it, it))

    all_cells: list[pd.DataFrame] = []
    all_coloc: list[dict] = []

    for img_path, scene_idx, scene_name in scene_items:
        scene_label = f"_s{scene_idx:02d}" if scene_name else ""
        output_stem = img_path.stem + scene_label
        label = f"{img_path.name} (scene {scene_idx}: {scene_name})" if scene_name else str(img_path)
        print(f"\nProcessing: {label}")
        try:
            cell_df, coloc_results = process_image(
                img_path,
                nucleus_channel=args.nucleus_channel,
                nucleus_marker=args.nucleus_marker,
                quantify_channels=args.quantify_channels,
                colocalize_pairs=colocalize_pairs,
                output_dir=args.output,
                min_cell_size=args.min_cell_size,
                max_cell_size=args.max_cell_size,
                segmentation_method=args.segmentation,
                cellpose_diameter=args.cellpose_diameter,
                cellpose_gpu=args.cellpose_gpu,
                scene=scene_idx,
                output_stem=output_stem,
            )
            all_cells.append(cell_df)
            all_coloc.extend(coloc_results)
        except Exception as exc:
            print(f"  ERROR processing {label}: {exc}")

    if all_cells:
        cells_df = pd.concat(all_cells, ignore_index=True)
        cells_path = args.output / "measurements.csv"
        cells_df.to_csv(cells_path, index=False)
        print(f"\nSaved {len(cells_df)} cell measurements -> {cells_path}")
    else:
        print("\nNo cells measured; no CSV written.")

    if all_coloc:
        coloc_df = pd.DataFrame(all_coloc)
        coloc_path = args.output / "colocalization.csv"
        coloc_df.to_csv(coloc_path, index=False)
        print(f"Saved colocalization results -> {coloc_path}")

    print("\nDone.")
    if all_cells:
        print(f"  Scenes processed : {cells_df['image'].nunique()}")
        print(f"  Total cells      : {len(cells_df)}")
        print(f"  Overlays saved   : {args.output / 'overlays'}")


if __name__ == "__main__":
    main()
