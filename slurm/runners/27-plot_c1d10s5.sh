#!/bin/bash
# R1-M4, Sect. 4.4: the figures of Sects 4.2 and 4.3 for the c1d10s5 grid, with the flags of
# raw/runners/paper/section_42.sh and section_43.sh (HF):
#   best: optimum of each region and their combination (r likelihood, BB spectra), as Fig. 8d-e;
#   comparison: K-means against multi-resolution (r likelihood, BB spectra, parameter maps,
#               patches), as Figs 9 (bottom), 10, 11 and 12;
#   chain: bias-variance chain of Fig. 7 through the grid rows of the low-latitude region.
source "$(dirname "$0")/_revision_common.sh"
GOAL="R1-M4: Sect. 4.4 figures (c1d10s5)"
SNAP=RESULTS/REVISION/BEST_C1D10S5/SNAPSHOT
OUT=RESULTS/REVISION/PLOT_C1D10S5
XLIM=${XLIM:-"-0.002 0.01"}
export FURAX_CS_R_TEMPLATE=injection

PLOTS="$OUT/best_config/*.pdf" submit_job PLOT_C1D10S5_BEST "" REVISION/PLOT_C1D10S5/best "$CPU_SMALL_ARGS" 01:00:00 \
    r_analysis plot --parquet-dir "$SNAP" -r GAL020 GAL040 GAL060 KMEANS \
    -t "Best hi-lat" "Best mid-lat" "Best low-lat" "All Combined" \
    --output-format pdf --font-size 22 --color Blue Orange Red Green \
    --s-legend-anchor 1.2 1.2 --s-figsize 10 8 --xlim $XLIM -ar -as -o "$OUT/best_config"

PLOTS="$OUT/comparison_combined/*.pdf" submit_job PLOT_C1D10S5_CMP "" REVISION/PLOT_C1D10S5/comparison "$CPU_SMALL_ARGS" 01:00:00 \
    r_analysis plot --parquet-dir "$SNAP" -r MULTIRES KMEANS -t "Multi-res" "This work" \
    --output-format pdf --font-size 22 -ar -as -pp -pt --s-legend-anchor 1.1 1.1 --xlim $XLIM \
    --color "#6A0DAD" "Green" -o "$OUT/comparison_combined"

PLOTS="$OUT/chain/*.pdf" submit_job PLOT_C1D10S5_CHAIN "" REVISION/PLOT_C1D10S5/chain "$CPU_SMALL_ARGS" 01:00:00 \
    revision-analysis -o "$OUT/chain" plot-chain --grid-dir RESULTS/REVISION/GRID_C1D10S5 --region GAL060 \
    --grid-chain ${GRID_CHAIN:-400 400 3600} --r-sys r_sys_lsq --clip ${CLIP:-0.02}
