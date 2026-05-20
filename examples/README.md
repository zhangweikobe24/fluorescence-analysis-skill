# Example Data

## Recommended test datasets

### BBBC (Broad Bioimage Benchmark Collection)
Free, well-annotated fluorescence images:
- **BBBC006** — human U2OS cells, DAPI nucleus + actin + tubulin (3-channel TIFF stacks)
  Download: https://bbbc.broadinstitute.org/BBBC006
- **BBBC008** — human HT29 colon cancer cells, DAPI + actin
  Download: https://bbbc.broadinstitute.org/BBBC008

### Cell Image Library
- Search for "fluorescence" at http://www.cellimagelibrary.org/

## Quick start with BBBC006

```bash
# 1. Download and unzip BBBC006 into examples/BBBC006/
# 2. Run the analysis
python -m fluorescence_analysis.run_analysis \
    --images examples/BBBC006/ \
    --nucleus-channel 0 \
    --quantify-channels 0 1 2 \
    --colocalize 1 2 \
    --output examples/BBBC006_results/
```

Or open this project in Claude Code and run:
```
/fluorescence-analysis
```

## Expected outputs

After a successful run you will find:
```
results/
├── measurements.csv       # one row per cell: area, intensity per channel, morphology
├── colocalization.csv     # one row per image x channel pair: Pearson r, Manders M1/M2, overlap K
└── overlays/
    ├── <image>_overlay.png    # nucleus channel + segmentation boundary overlay
    └── <image>_channels.png   # all channels side-by-side + composite overlay
```
