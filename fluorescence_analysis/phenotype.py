"""
Cell phenotyping: classify cells as marker-positive or -negative.

Three thresholding methods:
  manual      -- user-specified value per marker
  statistical -- mean + N*SD  or  Nth percentile
  gmm         -- 2-component Gaussian Mixture Model (automatic bimodal split)

Usage:
    python -m fluorescence_analysis.phenotype \
        --measurements results/measurements.csv \
        --method gmm \
        --output results/phenotypes/
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Threshold methods
# ---------------------------------------------------------------------------

def _mean_col(ch: str) -> str:
    return f"{ch}_mean"


def threshold_manual(series: pd.Series, value: float) -> tuple[pd.Series, float]:
    """Apply a fixed user-specified threshold."""
    return series > value, float(value)


def threshold_statistical(
    series: pd.Series, stat_method: str = "mean+2sd"
) -> tuple[pd.Series, float]:
    """Threshold = mean + N*SD  or  Nth percentile of the distribution.

    stat_method options:
        mean+2sd, mean+3sd, p90, p95, p99
    """
    vals = series.dropna()
    if stat_method == "mean+2sd":
        thresh = vals.mean() + 2 * vals.std()
    elif stat_method == "mean+3sd":
        thresh = vals.mean() + 3 * vals.std()
    elif stat_method.startswith("p"):
        pct = int(stat_method[1:])
        thresh = float(np.percentile(vals, pct))
    else:
        raise ValueError(f"Unknown stat_method: {stat_method!r}")
    return series > thresh, float(thresh)


def threshold_gmm(series: pd.Series) -> tuple[pd.Series, float]:
    """Fit a 2-component GMM; threshold at the crossing point of the two Gaussians.

    Falls back to statistical (mean+2sd) if the data appears unimodal
    (i.e. the two GMM means are very close together).
    """
    try:
        from sklearn.mixture import GaussianMixture
    except ImportError:
        raise ImportError("GMM method requires scikit-learn: pip install scikit-learn")

    from scipy.stats import norm

    vals = series.dropna().values.reshape(-1, 1)
    gmm = GaussianMixture(n_components=2, random_state=0, max_iter=200)
    gmm.fit(vals)

    means = gmm.means_.flatten()
    stds = np.sqrt(gmm.covariances_.flatten())
    weights = gmm.weights_

    lo_idx, hi_idx = np.argsort(means)
    lo_mean, hi_mean = means[lo_idx], means[hi_idx]

    # If the two components overlap heavily the data is effectively unimodal
    separation = (hi_mean - lo_mean) / (stds[lo_idx] + stds[hi_idx] + 1e-9)
    if separation < 0.5:
        return threshold_statistical(series, "mean+2sd")

    # Find crossing: sample densely between the two means
    x = np.linspace(lo_mean, hi_mean, 10000)
    p_lo = weights[lo_idx] * norm.pdf(x, lo_mean, stds[lo_idx])
    p_hi = weights[hi_idx] * norm.pdf(x, hi_mean, stds[hi_idx])
    diff = p_hi - p_lo
    # Crossing is where diff changes sign (p_hi overtakes p_lo)
    sign_changes = np.where(np.diff(np.sign(diff)))[0]
    if len(sign_changes):
        thresh = float(x[sign_changes[0]])
    else:
        thresh = float((lo_mean + hi_mean) / 2)

    return series > thresh, thresh


# ---------------------------------------------------------------------------
# Visualisation
# ---------------------------------------------------------------------------

def save_histograms(
    df: pd.DataFrame,
    channels: list[str],
    thresholds: dict[str, float],
    output_dir: Path,
) -> None:
    """One histogram per marker with threshold line and positive-cell count."""
    output_dir.mkdir(parents=True, exist_ok=True)
    for ch in channels:
        col = _mean_col(ch)
        if col not in df.columns:
            continue
        vals = df[col].dropna()
        thresh = thresholds.get(ch)

        fig, ax = plt.subplots(figsize=(7, 4))
        ax.hist(vals, bins=100, color="steelblue", alpha=0.7, edgecolor="none")

        if thresh is not None:
            ax.axvline(thresh, color="red", linewidth=1.5,
                       label=f"threshold = {thresh:.3f}")
            n_pos = int((vals > thresh).sum())
            pct = n_pos / len(vals) * 100
            ax.set_title(f"{ch}  —  {n_pos} positive cells ({pct:.1f}%)")
        else:
            ax.set_title(ch)

        ax.set_xlabel("Mean intensity per cell")
        ax.set_ylabel("Cell count")
        ax.legend(fontsize=9)
        plt.tight_layout()
        plt.savefig(output_dir / f"{ch}_histogram.png", dpi=150)
        plt.close(fig)


def save_dotplots(
    df: pd.DataFrame,
    channels: list[str],
    thresholds: dict[str, float],
    output_dir: Path,
    max_pairs: int = 6,
) -> None:
    """Scatter dot plots for every pair of markers (up to max_pairs)."""
    from itertools import combinations

    output_dir.mkdir(parents=True, exist_ok=True)
    pairs = list(combinations(channels, 2))[:max_pairs]
    for ch_x, ch_y in pairs:
        cx, cy = _mean_col(ch_x), _mean_col(ch_y)
        if cx not in df.columns or cy not in df.columns:
            continue

        fig, ax = plt.subplots(figsize=(6, 5))
        ax.scatter(df[cx], df[cy], s=2, alpha=0.3, color="steelblue", rasterized=True)

        tx = thresholds.get(ch_x)
        ty = thresholds.get(ch_y)
        if tx is not None:
            ax.axvline(tx, color="red", linewidth=1, linestyle="--", alpha=0.8)
        if ty is not None:
            ax.axhline(ty, color="red", linewidth=1, linestyle="--", alpha=0.8)

        ax.set_xlabel(f"{ch_x} mean intensity")
        ax.set_ylabel(f"{ch_y} mean intensity")
        ax.set_title(f"{ch_x} vs {ch_y}")
        plt.tight_layout()
        plt.savefig(output_dir / f"{ch_x}_vs_{ch_y}_dotplot.png", dpi=150)
        plt.close(fig)


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def classify_cells(
    df: pd.DataFrame,
    channels: list[str],
    method: str,
    manual_thresholds: dict[str, float] | None = None,
    stat_method: str = "mean+2sd",
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Add <marker>_pos columns to df.  Returns (updated_df, thresholds_dict)."""
    thresholds: dict[str, float] = {}
    manual_thresholds = manual_thresholds or {}

    for ch in channels:
        col = _mean_col(ch)
        if col not in df.columns:
            print(f"  Warning: {col} not found — skipping {ch}")
            continue

        if method == "manual":
            if ch not in manual_thresholds:
                print(f"  Warning: no threshold given for {ch} — skipping")
                continue
            pos, thresh = threshold_manual(df[col], manual_thresholds[ch])
        elif method == "statistical":
            pos, thresh = threshold_statistical(df[col], stat_method)
        elif method == "gmm":
            pos, thresh = threshold_gmm(df[col])
        else:
            raise ValueError(f"Unknown method: {method!r}")

        df[f"{ch}_pos"] = pos.astype(int)
        thresholds[ch] = thresh
        n_pos = int(pos.sum())
        print(f"  {ch:20s}  threshold={thresh:.4f}  "
              f"positive={n_pos}/{len(df)} ({n_pos/len(df)*100:.1f}%)")

    return df, thresholds


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Classify cells as marker-positive or -negative",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--measurements", required=True, type=Path,
                        help="Path to measurements.csv from run_analysis")
    parser.add_argument(
        "--method",
        choices=["manual", "statistical", "gmm"],
        default="gmm",
        help=(
            "manual     -- provide --thresholds per marker\n"
            "statistical -- mean+2sd / mean+3sd / p90 / p95 / p99\n"
            "gmm        -- 2-component Gaussian Mixture Model"
        ),
    )
    parser.add_argument(
        "--thresholds",
        default=None,
        help="Comma-separated marker=value pairs for manual mode, e.g. 'PDL1=2.5,CD8=1.0'",
    )
    parser.add_argument(
        "--stat-method",
        default="mean+2sd",
        choices=["mean+2sd", "mean+3sd", "p90", "p95", "p99"],
        help="Statistical threshold method (ignored unless --method statistical)",
    )
    parser.add_argument("--channels", nargs="+", default=None,
                        help="Marker names to phenotype (default: all *_mean columns except DAPI)")
    parser.add_argument("--output", type=Path, default=None,
                        help="Output directory (default: <measurements_dir>/phenotypes/)")
    parser.add_argument("--dotplots", action="store_true", default=False,
                        help="Also save pairwise marker scatter plots")
    args = parser.parse_args(argv)

    df = pd.read_csv(args.measurements)

    # Auto-detect channels: all *_mean columns, skip DAPI and Autofluorescence
    skip = {"dapi", "autofluorescence", "af"}
    if args.channels is None:
        args.channels = [
            col[:-5]  # strip "_mean"
            for col in df.columns
            if col.endswith("_mean") and col[:-5].lower() not in skip
        ]

    print(f"Phenotyping {len(args.channels)} markers: {args.channels}")
    print(f"Method: {args.method}" +
          (f" ({args.stat_method})" if args.method == "statistical" else ""))
    print()

    # Parse manual thresholds
    manual_thresholds: dict[str, float] = {}
    if args.thresholds:
        for pair in args.thresholds.split(","):
            k, v = pair.strip().split("=")
            manual_thresholds[k.strip()] = float(v.strip())

    output_dir = args.output or args.measurements.parent / "phenotypes"
    output_dir.mkdir(parents=True, exist_ok=True)

    df, thresholds = classify_cells(
        df,
        channels=args.channels,
        method=args.method,
        manual_thresholds=manual_thresholds,
        stat_method=args.stat_method,
    )

    # Save phenotyped cell table
    pheno_path = output_dir / "phenotypes.csv"
    df.to_csv(pheno_path, index=False)
    print(f"\nSaved phenotyped cell table -> {pheno_path}")

    # Per-image summary: count and % positive per marker per image
    pos_cols = [f"{ch}_pos" for ch in thresholds]
    if pos_cols and "image" in df.columns:
        rows = []
        for img, grp in df.groupby("image"):
            row = {"image": img, "total_cells": len(grp)}
            for ch in thresholds:
                col = f"{ch}_pos"
                n = int(grp[col].sum())
                row[f"{ch}_positive_n"] = n
                row[f"{ch}_positive_pct"] = round(n / len(grp) * 100, 2)
            rows.append(row)
        summary_df = pd.DataFrame(rows)
        summary_path = output_dir / "phenotype_summary.csv"
        summary_df.to_csv(summary_path, index=False)
        print(f"Saved per-image summary    -> {summary_path}")

    # Histograms
    hist_dir = output_dir / "histograms"
    save_histograms(df, list(thresholds.keys()), thresholds, hist_dir)
    print(f"Saved histograms           -> {hist_dir}")

    # Optional dot plots
    if args.dotplots:
        dot_dir = output_dir / "dotplots"
        save_dotplots(df, list(thresholds.keys()), thresholds, dot_dir)
        print(f"Saved dot plots            -> {dot_dir}")

    print("\nThresholds applied:")
    for ch, t in thresholds.items():
        print(f"  {ch}: {t:.4f}")


if __name__ == "__main__":
    main()
