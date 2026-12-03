#!/bin/bash
# Referee 2, comment 5: FGBuster TNC on a 40-core CPU node (rzt@cpu) against FURAX AdaTopK on
# one H100 (rzt@h100), same data, patches, start point and bounds (c1d1s1, ALL-GALACTIC).
# Per K: prepare (patches + noisy data, written once) -> AdaTopK fits (one job, all seeds and
# the noise-free fit) and TNC fits (one CPU job per seed, plus the noise-free fit) -> evaluate.
#   Trial:  KS=100 SEEDS="0 1" CPU_TIME=02:00:00 CPU_ARGS="${CPU_ARGS/qos_cpu-t3/qos_cpu-dev}" \
#           H100_ARGS="$H100_DEV_ARGS" ./14-bench_tnc_adatopk.sh
source "$(dirname "$0")/_revision_common.sh"
GOAL="R2-5: TNC (CPU) vs AdaTopK (H100) benchmark"

OUT=RESULTS/REVISION/BENCH_TNC_ADATOPK
KS=${KS:-"100 300 1000 3000 10000"}
CPU_TIME=${CPU_TIME:-20:00:00}
GPU_TIME=${GPU_TIME:-05:00:00}
seeds_for() { if [ -n "${SEEDS:-}" ]; then echo "$SEEDS"; elif [ "$1" -ge 3000 ]; then echo "0 1 2 3 4"; else echo "0 1 2 3 4 5 6 7 8 9"; fi; }
COMMON="-tag c1d1s1 -m ALL-GALACTIC -i LiteBIRD --linear-solver block -o $OUT"
export OMP_NUM_THREADS=40   # TNC: numpy/BLAS threads on the CPU node

for K in $KS; do
    S=$(seeds_for "$K")
    jp=$(submit_job "BENCH_PREP_K$K" "" "REVISION/BENCH/prep_K$K" "$H100_ARGS" 01:00:00 \
        bench-tnc-adatopk prepare --total-patches "$K" --seeds $S $COMMON)
    ids=()
    ids+=("$(submit_job "BENCH_ADA_K$K" "$(afterok "$jp")" "REVISION/BENCH/adatopk_K$K" "$H100_ARGS" "$GPU_TIME" \
        bench-tnc-adatopk fit --method adatopk --total-patches "$K" --seeds $S --syst $COMMON)")
    for s in $S; do
        [ -f "$OUT/K$K/tnc/seed$s.npz" ] && { echo "Skipping TNC K=$K seed $s (done)"; continue; }
        ids+=("$(submit_job "BENCH_TNC_K${K}_s$s" "$(afterok "$jp")" "REVISION/BENCH/tnc_K${K}_s$s" "$CPU_ARGS" "$CPU_TIME" \
            bench-tnc-adatopk fit --method tnc --total-patches "$K" --seeds "$s" $COMMON)")
    done
    if [ ! -f "$OUT/K$K/tnc/syst.npz" ]; then
        ids+=("$(submit_job "BENCH_TNC_K${K}_syst" "$(afterok "$jp")" "REVISION/BENCH/tnc_K${K}_syst" "$CPU_ARGS" "$CPU_TIME" \
            bench-tnc-adatopk fit --method tnc --total-patches "$K" --syst $COMMON)")
    fi
    submit_job "BENCH_EVAL_K$K" "$(afterok "${ids[@]}")" "REVISION/BENCH/eval_K$K" "$H100_ARGS" 02:00:00 \
        bench-tnc-adatopk evaluate --total-patches "$K" $COMMON
done
