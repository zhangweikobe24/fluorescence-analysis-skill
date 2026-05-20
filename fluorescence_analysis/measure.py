"""Per-cell morphology and intensity measurements."""

import numpy as np
import pandas as pd
from skimage import measure


def measure_cells(labels: np.ndarray, channels: dict) -> pd.DataFrame:
    """Measure morphology and fluorescence intensity for each labeled cell.

    Args:
        labels: 2-D integer label array from segment_nuclei().
        channels: Mapping of channel name -> 2-D float array (same spatial shape as labels).

    Returns:
        DataFrame with one row per cell. Columns: label, area, perimeter, eccentricity,
        solidity, equivalent_diameter, aspect_ratio, centroid_y, centroid_x, and
        <name>_mean / <name>_max / <name>_total for each channel.
    """
    morph_props = measure.regionprops_table(
        labels,
        properties=[
            "label",
            "area",
            "perimeter",
            "eccentricity",
            "solidity",
            "equivalent_diameter",
            "major_axis_length",
            "minor_axis_length",
            "centroid",
        ],
    )
    df = pd.DataFrame(morph_props)
    df.rename(
        columns={"centroid-0": "centroid_y", "centroid-1": "centroid_x"},
        inplace=True,
    )
    minor = df["minor_axis_length"].replace(0, np.nan)
    df["aspect_ratio"] = df["major_axis_length"] / minor

    for ch_name, ch_img in channels.items():
        int_props = measure.regionprops_table(
            labels,
            intensity_image=ch_img.astype(float),
            properties=["label", "mean_intensity", "max_intensity"],
        )
        int_df = pd.DataFrame(int_props)
        df[f"{ch_name}_mean"] = int_df["mean_intensity"].values
        df[f"{ch_name}_max"] = int_df["max_intensity"].values
        df[f"{ch_name}_total"] = int_df["mean_intensity"].values * df["area"].values

    return df
