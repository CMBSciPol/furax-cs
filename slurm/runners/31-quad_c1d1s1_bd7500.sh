#!/bin/bash
# Referee 1, minor comment 8: combined constraint of the configuration selected by the quadrature
# sum on c1d1s1, with the mid-latitude K_beta_d of Table 3 (7500): hi-lat (7000, 300, 300) =
# raw/c1d1s1/best (HF), mid-lat (7500, 500, 50) = new full run (fit settings of runner 29), in raw/c1d1s1/best_quadrature,
# low-lat (9685, 2500, 300) = sweep run raw/c1d1s1/sweeps/BD10000_TDXXX_BS300 (HF), combined in one snapshot.
source "$(dirname "$0")/_revision_common.sh"
GOAL="R1-m8: quadrature selection with K_bd = 7500 in GAL040 (c1d1s1)"
HF_RAW="$HF_HOME/hub/datasets--ASKabalan--furax-cs-results/snapshots/$(cat "$HF_HOME/hub/datasets--ASKabalan--furax-cs-results/refs/main")/raw"
OUT=RESULTS/REVISION/QUAD_C1D1S1_BD7500
FIT="-s ADABK0 -mi ${MAX_ITER:-15000} --rtol 1e-18 --atol 1e-18 --cooldown 50 --linear-solver block"
SNAP="--sky c1d1s1 --no-images --max-size 10 -mi 2000 -s optax_lbfgs --linear-solver block -n 64 -i LiteBIRD"

j_run=$(submit_job KM_C1D1S1_BD7500_BS50_GAL040 "" REVISION/QUAD_C1D1S1_BD7500/kmeans_GAL040 "$V100_ARGS" 05:00:00 \
    kmeans-model -n 64 -ns 40 -nr 1.0 -pc 7500 500 50 -tag c1d1s1 -m GAL040 -i LiteBIRD $FIT \
    --name kmeans_c1d1s1_BD7500_TD500_BS50_GAL040 -o "$OUT/KMEANS")

submit_job SNAP_C1D1S1_QUAD "$(afterok "$j_run")" REVISION/QUAD_C1D1S1_BD7500/snap_combined "$V100_ARGS" 01:00:00 \
    r_analysis snap -r BestRun_GAL020 BD7500_TD500_BS50_GAL040 BD10000_TD2500_BS300_GAL060 --combine --name QUADRATURE \
    -ird "$HF_RAW/c1d1s1/best/" "$HF_RAW/c1d1s1/best_quadrature/" "$HF_RAW/c1d1s1/sweeps/BD10000_TDXXX_BS300/" $SNAP \
    -o "$OUT/combined.parquet"
