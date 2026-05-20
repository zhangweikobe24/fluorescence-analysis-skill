# fluorescence-analysis-skill

A **Claude Code slash command skill** for end-to-end fluorescence microscopy image analysis.
Open any project folder containing images, run `/fluorescence-analysis`, and Claude will segment cells, quantify intensity, measure morphology, and compute colocalization — no coding required.

---

## What it does

| Step | Output |
|------|--------|
| Nucleus segmentation (Otsu + watershed) | Per-cell label mask |
| Morphology measurement | Area, perimeter, eccentricity, solidity, aspect ratio, centroid |
| Intensity quantification | Mean, max, total intensity per cell per channel |
| Colocalization analysis | Pearson r, Manders M1/M2, overlap coefficient K |
| Figures | Segmentation overlay PNG + multi-channel overview PNG per image |
| Tables | `measurements.csv` (per cell) · `colocalization.csv` (per image) |

---

## Supported image formats

Reads any format via [aicsimageio](https://github.com/AllenCellModeling/aicsimageio) with a tifffile fallback:

| Format | Notes |
|--------|-------|
| `.tif` / `.tiff` | Single-plane or multi-channel stacks |
| `.nd2` | Nikon NIS-Elements (requires `aicsimageio[nd2]`) |
| `.czi` | Zeiss ZEN (requires `aicsimageio[czi]`) |
| `.lif` | Leica (requires `aicsimageio[lif]`) |
| `.png` / `.jpg` | Converted fluorescence exports |

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/fluorescence-analysis-skill.git
cd fluorescence-analysis-skill
```

### 2. Install the Python package

```bash
pip install -e .
```

### 3. Add the skill to your Claude Code project

Copy `.claude/commands/fluorescence-analysis.md` into your project's `.claude/commands/` folder,
or add the cloned repo to your global Claude Code commands path so the skill is available everywhere.

---

## Usage

### Via Claude Code (recommended)

1. Open a project folder containing your fluorescence images in Claude Code.
2. Run:
   ```
   /fluorescence-analysis
   ```
3. Claude will ask a few questions (nucleus channel, channels to quantify, etc.) and run the full pipeline.

### Via command line

```bash
python -m fluorescence_analysis.run_analysis \
    --images path/to/images/ \
    --nucleus-channel 0 \
    --quantify-channels 0 1 2 \
    --colocalize 1 2 \
    --output results/
```

Full options:

```
--images              Image file(s) or directory (required)
--nucleus-channel     0-indexed channel for DAPI/nucleus (default: 0)
--quantify-channels   Channels to measure intensity for (default: all)
--colocalize          Channel index pairs for colocalization, e.g. 1 2
--output              Output directory (default: results/)
--min-cell-size       Minimum cell area in pixels (default: 100)
--max-cell-size       Maximum cell area in pixels (default: 50000)
```

---

## Output files

```
results/
├── measurements.csv        # per-cell table
├── colocalization.csv      # per-image colocalization metrics
└── overlays/
    ├── <name>_overlay.png      # raw nucleus + label overlay
    └── <name>_channels.png     # all channels + composite
```

### `measurements.csv` columns

`image`, `label`, `area`, `perimeter`, `eccentricity`, `solidity`, `equivalent_diameter`,
`aspect_ratio`, `centroid_y`, `centroid_x`, `ch0_mean`, `ch0_max`, `ch0_total`, `ch1_mean`, ...

### `colocalization.csv` columns

`image`, `channel_1`, `channel_2`, `pearson_r`, `manders_m1`, `manders_m2`, `overlap_k`

---

## Requirements

- Python >= 3.9
- `numpy`, `scipy`, `pandas`, `scikit-image>=0.19`, `tifffile`, `aicsimageio`, `matplotlib`, `seaborn`
- [Claude Code](https://claude.ai/code) (for the `/fluorescence-analysis` skill)

---

## Example data

See [`examples/README.md`](examples/README.md) for recommended free datasets (BBBC006, BBBC008).

---

## License

MIT
