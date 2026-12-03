#!/bin/bash
# Referee 1, minor comment 8: Fig. 8a-c with sqrt(r̂² + σ²(r)) (dashed) next to r̂ + σ(r)
# (solid) along the c1d1s1 sweeps, from the output of 17-metric_compare.sh.
source "$(dirname "$0")/_revision_common.sh"
PLOTS=${PLOTS:-"RESULTS/REVISION/PLOT_SWEEPS/gridding_*.pdf"}
GOAL="R1-m8: Fig. 8a-c with the quadrature metric"
submit_job PLOT_SWEEPS "" REVISION/PLOT_SWEEPS "${RES:-$CPU_SMALL_ARGS}" "${TIME:-00:30:00}" \
    revision-analysis -o RESULTS/REVISION/PLOT_SWEEPS plot-sweeps \
    --metric-json RESULTS/REVISION/METRIC_COMPARE/metric_compare.json
