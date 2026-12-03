#!/bin/bash
# Referee 1, major comment 4: full 3D K-means grid on the c1d10s5 sky, 40 noise realisations,
# three Galactic regions, block-diagonal linear solve. One job per (region, chunk); a chunk
# that finished leaves chunk_XXXX.done and is skipped.
#   Trial:  MASKS=GAL020 CHUNKS=0 MAX_CONFIGS=6 RES="$V100_DEV_ARGS" TIME=01:00:00 ./12-kmeans_grid_c1d10s5.sh
source "$(dirname "$0")/_revision_common.sh"
GOAL="R1-M4: c1d10s5 full K-means grid"

SKY=c1d10s5
OUT=${OUT:-RESULTS/REVISION/GRID_C1D10S5}
BD_VALUES="100 250 500 $(seq -s ' ' 1000 500 10000)"
TS_VALUES="50 100 150 $(seq -s ' ' 200 200 5000)"   # T_d and beta_s
N_CHUNKS=${N_CHUNKS:-320}
MASKS=${MASKS:-"GAL020 GAL040 GAL060"}
CHUNKS=${CHUNKS:-$(seq 0 $((N_CHUNKS - 1)))}
RES=${RES:-$V100_ARGS}
TIME=${TIME:-20:00:00}

for MASK in $MASKS; do
    for c in $CHUNKS; do
        if [ -f "$OUT/kmeans_grid_${SKY}_${MASK}/chunk_$(printf %04d "$c").done" ]; then
            echo "Skipping $MASK chunk $c (done)"; continue
        fi
        submit_job "GRID_${MASK}_${c}" "" "REVISION/${RUN_TAG:-GRID}_${SKY}/${MASK}_${c}" "$RES" "$TIME" \
            kmeans-grid -n 64 -ns 40 -nr 1.0 -tag "$SKY" -m "$MASK" -i LiteBIRD \
            --bd-values $BD_VALUES --td-values $TS_VALUES --bs-values $TS_VALUES \
            -s ADABK0 -mi "${MAX_ITER:-15000}" --rtol 1e-18 --atol 1e-18 --cooldown 50 --linear-solver block \
            --chunk-index "$c" --n-chunks "$N_CHUNKS" ${MAX_CONFIGS:+--max-configs $MAX_CONFIGS} --vmap-batch "${VMAP_BATCH:-1}" -o "$OUT"
    done
done
