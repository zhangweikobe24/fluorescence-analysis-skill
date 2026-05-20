Perform an end-to-end fluorescence image analysis workflow on the images in this project.

## Step 1 — Discover images

Scan the current working directory and all subdirectories for fluorescence image files with these extensions: `.tif`, `.tiff`, `.png`, `.jpg`, `.jpeg`, `.nd2`, `.czi`, `.lif`. List every file you find with its relative path and file size. If no images are found, stop and tell the user.

## Step 2 — Gather parameters

Ask the user ALL of the following in a single message. Provide sensible defaults and explain the trade-offs where relevant.

### Segmentation method
Present these three options and ask the user to choose one:

| Option | Method | Speed | Accuracy | GPU? |
|--------|--------|-------|----------|------|
| **1. Watershed** | Classical Otsu threshold + distance transform | Fast (CPU) | Good for well-separated nuclei | No |
| **2. Cellpose** | Deep learning, nuclei model (v4) | Medium (GPU recommended) | Excellent for dense/overlapping nuclei | Yes — use `--cellpose-gpu` |
| **3. StarDist** | Deep learning, `2D_versatile_fluo` pretrained model | Medium (GPU via stardist-gpu env) | Excellent for round nuclei in tissue | Yes — requires stardist-gpu env |

### Other parameters

| Parameter | Question | Default |
|-----------|----------|---------|
| Nucleus marker | Which channel name contains the nucleus stain? | `DAPI` |
| Quantify channels | Which channels to measure intensity for? (`all` or e.g. `0 1 2`) | `all` |
| Colocalize | Channel pairs for colocalization (e.g. `1 2`, or `none`) | `none` |
| Output directory | Where to save results | `results` |
| Min cell size | Minimum cell area in pixels (removes debris) | `100` |
| Max cell size | Maximum cell area in pixels | `50000` |
| Cellpose diameter | Expected nucleus diameter in pixels — only if Cellpose selected (`auto` = estimate automatically) | `auto` |

Confirm all parameters with the user before proceeding.

## Step 3 — Install dependencies

Run:
```
pip install "numpy" "scipy" "pandas" "scikit-image>=0.19" "tifffile" "aicsimageio" "matplotlib" "seaborn"
```

Skip this step if the user is using the `stardist-gpu` environment (it already has all dependencies).

## Step 4 — Run the analysis

Choose the command based on the segmentation method selected:

### Option 1 — Watershed (default env)
```
"C:/Users/u0995017/.conda/envs/cellpose/python.exe" -m fluorescence_analysis.run_analysis \
  --images <image_path_or_directory> \
  --nucleus-marker <marker> \
  --segmentation watershed \
  --quantify-channels <channels> \
  --colocalize <pairs> \
  --output <output_dir> \
  --min-cell-size <min> \
  --max-cell-size <max>
```

### Option 2 — Cellpose GPU (cellpose env)
```
"C:/Users/u0995017/.conda/envs/cellpose/python.exe" -m fluorescence_analysis.run_analysis \
  --images <image_path_or_directory> \
  --nucleus-marker <marker> \
  --segmentation cellpose \
  --cellpose-gpu \
  --cellpose-diameter <diameter or omit for auto> \
  --quantify-channels <channels> \
  --colocalize <pairs> \
  --output <output_dir> \
  --min-cell-size <min> \
  --max-cell-size <max>
```

### Option 3 — StarDist GPU (stardist-gpu env via conda run)
```
"C:/ProgramData/anaconda3/Scripts/conda.exe" run -n stardist-gpu --no-capture-output \
  python -m fluorescence_analysis.run_analysis \
  --images <image_path_or_directory> \
  --nucleus-marker <marker> \
  --segmentation stardist \
  --quantify-channels <channels> \
  --colocalize <pairs> \
  --output <output_dir> \
  --min-cell-size <min> \
  --max-cell-size <max>
```

Rules:
- If the user said `all` for quantify-channels, omit that flag (auto-detects).
- If the user said `none` for colocalize, omit that flag.
- If Cellpose diameter is `auto`, omit `--cellpose-diameter`.
- Pass a directory to `--images` to batch-process all images in it.

Show the full command you are about to run, then execute it.

## Step 5 — Summarize results

After the run completes:

1. Read `<output_dir>/measurements.csv` and report:
   - Segmentation method used
   - Total cells detected and number of images processed
   - Mean ± SD of cell area
   - Mean ± SD of intensity per channel (named columns like `PDL1_mean`, `CD8_mean`, etc.)

2. If `<output_dir>/colocalization.csv` exists, report Pearson r, Manders M1/M2, and overlap K per image and channel pair.

3. List the overlay PNG files saved to `<output_dir>/overlays/`.

4. Highlight any images that failed (logged as `ERROR:` in output).

## Step 6 — Cell phenotyping (marker-positive classification)

Ask the user: "Would you like to classify cells as positive or negative for each marker?"

If yes, ask them to choose a thresholding method:

| # | Method | How it works | Best for |
|---|--------|-------------|----------|
| **1. GMM** | Fits a 2-component Gaussian Mixture Model to each marker's intensity histogram. Threshold = crossing point of the two Gaussians | Markers with clear bimodal (positive/negative) distributions — recommended default |
| **2. Statistical** | Threshold = mean + N×SD or Nth percentile of all cell intensities | Quick automated baseline; works when positive cells are a small minority |
| **3. Manual** | User provides a specific threshold value for each marker | When you have prior knowledge or want to match published cutoffs |

If they choose **Statistical**, also ask:
- Which formula? `mean+2sd` / `mean+3sd` / `p90` / `p95` / `p99`

If they choose **Manual**, ask them to provide thresholds in the format:
`PDL1=2.5, CD8=1.0, FoxP3=0.8, ...`
(Show the per-channel mean ± SD from Step 5 to help them decide.)

Ask also: "Would you like pairwise dot plots (scatter plots) between markers?" (yes/no, default no)

Then run the phenotyping script using the same Python interpreter as the segmentation step:

```
<python_or_conda_run> -m fluorescence_analysis.phenotype \
  --measurements <output_dir>/measurements.csv \
  --method <gmm|statistical|manual> \
  --stat-method <mean+2sd|mean+3sd|p90|p95|p99>  [if statistical] \
  --thresholds "PDL1=2.5,CD8=1.0,..."            [if manual] \
  --output <output_dir>/phenotypes/ \
  --dotplots                                       [if user said yes]
```

After running, report:
- For each marker: threshold used, number of positive cells, % positive per image
- Location of histograms (`<output_dir>/phenotypes/histograms/`)
- Location of `phenotypes.csv` (original measurements + `<marker>_pos` columns) and `phenotype_summary.csv`

If the user wants to **adjust thresholds** after seeing the histograms, re-run with `--method manual --thresholds "..."` using the revised values.

## Step 7 — Offer further analysis

Ask if the user would like:
- **Re-run with a different segmentation method** to compare cell counts
- **Re-run phenotyping with adjusted thresholds** after reviewing the histograms
- **Group comparison**: Statistical comparison between conditions (requires a metadata CSV mapping filenames to groups)
- **Summary figures**: Box plots / violin plots of intensity or morphology metrics, saved as PDF
- **Colocalization scatter plots**: Pixel-intensity scatter plots per channel pair
