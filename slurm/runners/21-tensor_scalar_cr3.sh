#!/bin/bash
# Sect. 4.4 rerun (only if 20 shows r = 4e-3 in the published runs): r = 3e-3 (cr3) and r = 0
# skies with uniform foregrounds (d0s0), uniform and over-parameterised configurations
# (settings of 06-tensor-scalar.sh), block-diagonal linear solve, then the snapshots.
source "$(dirname "$0")/_revision_common.sh"
GOAL="Sect. 4.4 rerun with r = 3e-3"
OUT=RESULTS/REVISION/TENSOR_TO_SCALAR_CR3
FIT="-s ADABK0 -mi ${MAX_ITER:-15000} --rtol 1e-18 --atol 1e-18 --cooldown 50 --linear-solver block"
ids=()
for TAG in cr3d0s0 c1d0s0; do
    for PCS in "1 1 1" "30000 1500 1500"; do
        read -r BD TD BS <<< "$PCS"
        NAME="kmeans_${TAG}_BD${BD}_TD${TD}_BS${BS}_ALL"
        [ -f "$OUT/$NAME/best_params.npz" ] && { echo "Skipping $NAME (done)"; continue; }
        ids+=("$(submit_job "T2S_${TAG}_BD$BD" "" "REVISION/T2S/$NAME" "$V100_ARGS" 10:00:00 \
            kmeans-model -n 64 -ns 40 -nr 1.0 -pc $BD $TD $BS -tag $TAG -m ALL -i LiteBIRD $FIT --name "$NAME" -o "$OUT")")
    done
done
# Snapshots and plots as raw/runners/paper/section_44.sh (HF): r = 0 with the CMB subtracted,
# r = 3e-3 with the CMB kept on the full sky (FURAX_CS_ALLOW_FULLSKY=1).
# SNAP_TAG (e.g. _INJTPL with FURAX_CS_R_TEMPLATE=injection) writes the snapshots and plots to
# SNAP$SNAP_TAG and PLOTS$SNAP_TAG, next to those of the default templates.
SNAP_TAG=${SNAP_TAG:-}
SNAP="-mi 10000 -s optax_lbfgs --linear-solver block -n 64 -i LiteBIRD --sky c1d0s0 --no-images --max-size 10"
dep=$(afterok "${ids[@]}")
export FURAX_CS_ALLOW_FULLSKY=0
j0=$(submit_job T2S_SNAP_R0 "$dep" REVISION/T2S/snap_r0$SNAP_TAG "$V100_ARGS" 05:00:00 \
    r_analysis snap -r 'kmeans_c1d0s0_BD1' 'kmeans_c1d0s0_BD30000' --name 'C1 BD1' 'C1 BD30000' \
    -ird "$OUT" $SNAP -o "$OUT/SNAP$SNAP_TAG/r0.parquet")
export FURAX_CS_ALLOW_FULLSKY=1
j3=$(submit_job T2S_SNAP_CR3 "$dep" REVISION/T2S/snap_cr3$SNAP_TAG "$V100_ARGS" 05:00:00 \
    r_analysis snap -r 'kmeans_cr3d0s0_BD1' 'kmeans_cr3d0s0_BD30000' --name 'CR3 BD1' 'CR3 BD30000' \
    -ird "$OUT" $SNAP -o "$OUT/SNAP$SNAP_TAG/r3e3.parquet")
unset FURAX_CS_ALLOW_FULLSKY
PLOTS="$OUT/PLOTS$SNAP_TAG/tensor_to_scalar/ALL/*.pdf" submit_job T2S_PLOT "$(afterok "$j0" "$j3")" REVISION/T2S/plot$SNAP_TAG "$CPU_SMALL_ARGS" 01:00:00 \
    r_analysis plot --parquet-dir "$OUT/SNAP$SNAP_TAG" \
    -r "C1 BD1" "C1 BD30000" "CR3 BD1" "CR3 BD30000" \
    -t "Low patches (r=0)" "High patches (r=0)" "Low patches (r=3e-3)" "High patches (r=3e-3)" \
    --output-format pdf --font-size 22 --xlim -0.0005 0.006 -as -ar \
    --color "#FFE119" "#4363D8" "#F58231" "#911EB4" -o "$OUT/PLOTS$SNAP_TAG/tensor_to_scalar" \
    --s-figsize 10 8 --r-figsize 12 8 --s-legend-anchor 1.1 0.75 --r-legend-anchor 1.3 0.90 \
    --r-plot 0 3e-3 --cl-obs-label
