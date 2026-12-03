#!/bin/bash
# Referee 1, minor comment 8: Table 3 with the mid-latitude K_beta_d of the recomputed sweep
# (7500 instead of 9629). Full run of (7500, 500, 150) in GAL040 with the fit settings of runner
# 15 (-mi 2000 caps every fit with the current code), then the snapshots and the plots of runner
# 28 with this run in place of the submitted GAL040 run. Since the HF reorganisation the three runs of
# Table 3 (this one included) are in raw/c1d1s1/best on HF, which the snaps read.
source "$(dirname "$0")/_revision_common.sh"
GOAL="R1-m8: Table 3 with K_bd = 7500 in GAL040 (c1d1s1)"
HF_RAW="$HF_HOME/hub/datasets--ASKabalan--furax-cs-results/snapshots/$(cat "$HF_HOME/hub/datasets--ASKabalan--furax-cs-results/refs/main")/raw"
OUT=RESULTS/REVISION/BEST_C1D1S1_BD7500
PLOT=RESULTS/REVISION/PLOT_C1D1S1_BD7500
NAME=kmeans_c1d1s1_BD7500_TD500_BS150_GAL040
FIT="-s ADABK0 -mi ${MAX_ITER:-15000} --rtol 1e-18 --atol 1e-18 --cooldown 50 --linear-solver block"
# the systematic map of the new run is computed by the first snap, with the settings of runner 13
SNAP="--sky c1d1s1 --no-images --max-size 10 -mi 2000 -s optax_lbfgs --linear-solver block -n 64 -i LiteBIRD"
KM_RUNS="BestRun_GAL020 BD7500_TD500_BS150_GAL040 BestRun_GAL060"

j_run=$(submit_job KM_C1D1S1_BD7500_GAL040 "" REVISION/BEST_C1D1S1_BD7500/kmeans_GAL040 "$V100_ARGS" 05:00:00 \
    kmeans-model -n 64 -ns 40 -nr 1.0 -pc 7500 500 150 -tag c1d1s1 -m GAL040 -i LiteBIRD $FIT \
    --name "$NAME" -o "$OUT/KMEANS")

# per region first: it caches the systematic map in the new run folder before the other snaps read it
j1=$(submit_job SNAP_C1D1S1_BD7500_REG "$(afterok "$j_run")" REVISION/BEST_C1D1S1_BD7500/snap_regions "$V100_ARGS" 01:00:00 \
    r_analysis snap -r $KM_RUNS --name GAL020 GAL040 GAL060 --noise-selection min-nll \
    -ird "$HF_RAW/c1d1s1/best/" $SNAP -o "$OUT/best_config/per_mask_best.parquet")
j2=$(submit_job SNAP_C1D1S1_BD7500_COMB "$(afterok "$j1")" REVISION/BEST_C1D1S1_BD7500/snap_combined "$V100_ARGS" 01:00:00 \
    r_analysis snap -r $KM_RUNS --combine --name COMBINED --noise-selection min-nll \
    -ird "$HF_RAW/c1d1s1/best/" $SNAP -o "$OUT/best_config/best_config.parquet")
j3=$(submit_job SNAP_C1D1S1_BD7500_KM "$(afterok "$j1")" REVISION/BEST_C1D1S1_BD7500/snap_kmeans "$V100_ARGS" 01:00:00 \
    r_analysis snap -r $KM_RUNS --combine --name KMEANS \
    -ird "$HF_RAW/c1d1s1/best/" $SNAP -o "$OUT/comparison/kmeans.parquet")
j4=$(submit_job SNAP_C1D1S1_BD7500_MR "" REVISION/BEST_C1D1S1_BD7500/snap_multires "$V100_ARGS" 01:00:00 \
    r_analysis snap -r ptep1_GAL020 ptep1_GAL040 ptep1_GAL060 --combine --name MULTIRES \
    -ird "$HF_RAW/c1d1s1/multires/" $SNAP -o "$OUT/comparison/multires.parquet")

PLOTS="$PLOT/best_config/*.pdf" submit_job PLOT_C1D1S1_BD7500_BEST "$(afterok "$j1" "$j2")" REVISION/PLOT_C1D1S1_BD7500/best "$CPU_SMALL_ARGS" 00:30:00 \
    r_analysis plot --parquet-dir "$OUT/best_config" -r GAL020 GAL040 GAL060 COMBINED \
    -t "Best hi-lat" "Best mid-lat" "Best low-lat" "All Combined" \
    --output-format pdf --font-size 22 --color Blue Orange Red Green \
    --s-legend-anchor 1.2 1.2 --s-figsize 10 8 -ar -as -ps -o "$PLOT/best_config"

PLOTS="$PLOT/comparison_combined/*.pdf" submit_job PLOT_C1D1S1_BD7500_CMP "$(afterok "$j3" "$j4")" REVISION/PLOT_C1D1S1_BD7500/comparison "$CPU_SMALL_ARGS" 00:30:00 \
    r_analysis plot --parquet-dir "$OUT/comparison" -r MULTIRES KMEANS -t "Multi-res" "This work" \
    --output-format pdf --font-size 22 -ar -as -pp -pt --s-legend-anchor 1.1 1.1 --xlim -0.001 0.0045 \
    --color "#6A0DAD" "Green" -o "$PLOT/comparison_combined"
