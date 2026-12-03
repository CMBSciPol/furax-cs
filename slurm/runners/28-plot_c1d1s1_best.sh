#!/bin/bash
# Referee 1, minor comment 8: Figs 8d-e, 10 and 11 of the c1d1s1 sky with the current r_analysis,
# from the run folders of the submitted paper on HF: the Table 3 runs raw/c1d1s1/best/kmeans_c1d1s1_BestRun_GAL0{2,6}0
# and raw/c1d1s1/best_submitted/kmeans_c1d1s1_BestRun_GAL040 (mid-latitude K_bd = 9629), and raw/c1d1s1/multires/ptep1_*
# (multi-resolution configuration of LITEBIRD_PTEP_2022). The snap and plot
# flags are those of raw/runners/paper/section_42.sh and section_43.sh (HF). The systematic maps
# are cached in the run folders, so the snaps read the HF cache and write nothing into it.
source "$(dirname "$0")/_revision_common.sh"
GOAL="R1-m8: Figs 8d-e, 10, 11 (c1d1s1) with the current r_analysis"
HF_RAW="$HF_HOME/hub/datasets--ASKabalan--furax-cs-results/snapshots/$(cat "$HF_HOME/hub/datasets--ASKabalan--furax-cs-results/refs/main")/raw"
OUT=RESULTS/REVISION/BEST_C1D1S1
PLOT=RESULTS/REVISION/PLOT_C1D1S1
SNAP="--sky c1d1s1 --no-images --max-size 10"

# section_42.sh: optimum of each region and their combination (Fig. 8d-e)
j1=$(submit_job SNAP_C1D1S1_REG "" REVISION/BEST_C1D1S1/snap_regions "$V100_ARGS" 01:00:00 \
    r_analysis snap -r BestRun_GAL020 BestRun_GAL040 BestRun_GAL060 --name GAL020 GAL040 GAL060 --noise-selection min-nll \
    -ird "$HF_RAW/c1d1s1/best/" "$HF_RAW/c1d1s1/best_submitted/" $SNAP -o "$OUT/best_config/per_mask_best.parquet")
j2=$(submit_job SNAP_C1D1S1_COMB "" REVISION/BEST_C1D1S1/snap_combined "$V100_ARGS" 01:00:00 \
    r_analysis snap -r BestRun_GAL020 BestRun_GAL040 BestRun_GAL060 --combine --name COMBINED --noise-selection min-nll \
    -ird "$HF_RAW/c1d1s1/best/" "$HF_RAW/c1d1s1/best_submitted/" $SNAP -o "$OUT/best_config/best_config.parquet")
# section_43.sh: K-means against multi-resolution, combined over the regions (Figs 10, 11)
j3=$(submit_job SNAP_C1D1S1_KM "" REVISION/BEST_C1D1S1/snap_kmeans "$V100_ARGS" 01:00:00 \
    r_analysis snap -r BestRun_GAL020 BestRun_GAL040 BestRun_GAL060 --combine --name KMEANS \
    -ird "$HF_RAW/c1d1s1/best/" "$HF_RAW/c1d1s1/best_submitted/" $SNAP -o "$OUT/comparison/kmeans.parquet")
j4=$(submit_job SNAP_C1D1S1_MR "" REVISION/BEST_C1D1S1/snap_multires "$V100_ARGS" 01:00:00 \
    r_analysis snap -r ptep1_GAL020 ptep1_GAL040 ptep1_GAL060 --combine --name MULTIRES \
    -ird "$HF_RAW/c1d1s1/multires/" $SNAP -o "$OUT/comparison/multires.parquet")

PLOTS="$PLOT/best_config/*.pdf" submit_job PLOT_C1D1S1_BEST "$(afterok "$j1" "$j2")" REVISION/PLOT_C1D1S1/best "$CPU_SMALL_ARGS" 00:30:00 \
    r_analysis plot --parquet-dir "$OUT/best_config" -r GAL020 GAL040 GAL060 COMBINED \
    -t "Best hi-lat" "Best mid-lat" "Best low-lat" "All Combined" \
    --output-format pdf --font-size 22 --color Blue Orange Red Green \
    --s-legend-anchor 1.2 1.2 --s-figsize 10 8 -ar -as -ps -o "$PLOT/best_config"

PLOTS="$PLOT/comparison_combined/*.pdf" submit_job PLOT_C1D1S1_CMP "$(afterok "$j3" "$j4")" REVISION/PLOT_C1D1S1/comparison "$CPU_SMALL_ARGS" 00:30:00 \
    r_analysis plot --parquet-dir "$OUT/comparison" -r MULTIRES KMEANS -t "Multi-res" "This work" \
    --output-format pdf --font-size 22 -ar -as -pp -pt --s-legend-anchor 1.1 1.1 --xlim -0.001 0.0045 \
    --color "#6A0DAD" "Green" -o "$PLOT/comparison_combined"
