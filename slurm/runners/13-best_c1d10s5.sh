#!/bin/bash
# Referee 1, major comment 4, after 12 has finished: per-region optimum of the c1d10s5 grid,
# its full run folders (same patches and fits as the grid rows), the multi-resolution
# configuration of LITEBIRD_PTEP_2022 on c1d10s5, and the snapshots (per region and combined).
source "$(dirname "$0")/_revision_common.sh"
GOAL="R1-M4: c1d10s5 optimum, multi-resolution and snapshots"

SKY=c1d10s5
GRID=RESULTS/REVISION/GRID_C1D10S5
OUT=RESULTS/REVISION/BEST_C1D10S5
BD_VALUES="100 250 500 $(seq -s ' ' 1000 500 10000)"
TS_VALUES="50 100 150 $(seq -s ' ' 200 200 5000)"
FIT="-s ADABK0 -mi ${MAX_ITER:-15000} --rtol 1e-18 --atol 1e-18 --cooldown 50 --linear-solver block"
# c1d10s5: likelihood on r with the templates of the injected CMB (decision of 24-11), r grid
# [-0.02, 0.08] with step 1e-5 (the stored r of the grid rows use the paper's grid and template)
export FURAX_CS_R_TEMPLATE=injection

j_sel=$(submit_job SEL_C1D10S5 "" REVISION/BEST_C1D10S5/select "$CPU_SMALL_ARGS" 01:00:00 \
    revision-analysis -o "$GRID/SELECT" grid-select --grid-dir "$GRID" --r-min -0.02 --r-max 0.08 --r-points 10001)

ids=()
for MASK in GAL020 GAL040 GAL060; do
    ids+=("$(submit_job "BEST_${MASK}" "$(afterok "$j_sel")" "REVISION/BEST_C1D10S5/kmeans_${MASK}" "$V100_ARGS" 05:00:00 \
        kmeans-grid -n 64 -ns 40 -nr 1.0 -tag "$SKY" -m "$MASK" -i LiteBIRD \
        --bd-values $BD_VALUES --td-values $TS_VALUES --bs-values $TS_VALUES $FIT \
        --vmap-batch 1 --save-best-from "$GRID/SELECT/grid_select.json" -o "$OUT/KMEANS")")
done
# multi-resolution configuration (Table 3 of the paper, runner 04)
declare -A UD=([GAL020]="64 0 2" [GAL040]="64 4 2" [GAL060]="64 8 4")
for MASK in GAL020 GAL040 GAL060; do
    NAME="ptep_${SKY}_MULTIRES_${MASK}"
    [ -f "$OUT/MULTIRES/$NAME/best_params.npz" ] && { echo "Skipping $NAME (done)"; continue; }
    ids+=("$(submit_job "MR_${MASK}" "" "REVISION/BEST_C1D10S5/multires_${MASK}" "$V100_ARGS" 05:00:00 \
        ptep-model -n 64 -ns 40 -nr 1.0 -ud ${UD[$MASK]} -tag "$SKY" -m "$MASK" -i LiteBIRD $FIT \
        --name "$NAME" -o "$OUT/MULTIRES")")
done

SNAP="--sky $SKY -mi 2000 -s optax_lbfgs --linear-solver block -n 64 -i LiteBIRD --r-grid -0.02 0.08 10001"
dep=$(afterok "${ids[@]}")
submit_job SNAP_C1D10S5_REG "$dep" REVISION/BEST_C1D10S5/snap_regions "$V100_ARGS" 05:00:00 \
    r_analysis snap -r 'BD(\d+)_TD(\d+)_BS(\d+)_GAL0([246])0' -ird "$OUT/KMEANS" $SNAP \
    -o "$OUT/SNAPSHOT/kmeans_c1d10s5_regions.parquet"
submit_job SNAP_C1D10S5_KM "$dep" REVISION/BEST_C1D10S5/snap_kmeans "$V100_ARGS" 05:00:00 \
    r_analysis snap -r "kmeans_${SKY}" -ird "$OUT/KMEANS" $SNAP --combine --name KMEANS \
    -o "$OUT/SNAPSHOT/kmeans_c1d10s5_combined.parquet"
submit_job SNAP_C1D10S5_MR "$dep" REVISION/BEST_C1D10S5/snap_multires "$V100_ARGS" 05:00:00 \
    r_analysis snap -r "ptep_${SKY}_MULTIRES" -ird "$OUT/MULTIRES" $SNAP --combine --name MULTIRES \
    -o "$OUT/SNAPSHOT/multires_c1d10s5_combined.parquet"
