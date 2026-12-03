#!/bin/bash
# Referee 2, comment 5: new Fig. 4, wall-clock time per fit of FGBuster TNC and FURAX AdaTopK
# against the total number of patches, from the output of 14-bench_tnc_adatopk.sh.
source "$(dirname "$0")/_revision_common.sh"
PLOTS=${PLOTS:-"RESULTS/REVISION/PLOT_BENCH/runtime_comparison.pdf"}
GOAL="R2-5: new Fig. 4 (TNC vs AdaTopK benchmark)"
submit_job PLOT_BENCH "" REVISION/PLOT_BENCH "${RES:-$CPU_SMALL_ARGS}" "${TIME:-00:30:00}" \
    revision-analysis -o RESULTS/REVISION/PLOT_BENCH plot-bench \
    --bench-dir RESULTS/REVISION/BENCH_TNC_ADATOPK
