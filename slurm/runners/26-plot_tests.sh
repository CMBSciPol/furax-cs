#!/bin/bash
# Referee 2 comment 1 (coverage) and referee 1 major comment 3 (CMB retained): figures from the
# outputs of 15-coverage_c1d1s1.sh and 16-cmb_retained.sh (per-realisation 68% intervals,
# paired difference between the two configurations, patch counts selected with the CMB kept).
source "$(dirname "$0")/_revision_common.sh"
GOAL="R2-1 and R1-M3: figures of the coverage and CMB-retained tests"
# TAG (e.g. _INJTPL) reads COVERAGE_C1D1S1/ANALYSIS$TAG and CMB_RETAINED$TAG, writes PLOT_TESTS$TAG
TAG=${TAG:-}
OUT=RESULTS/REVISION/PLOT_TESTS$TAG
PLOTS=${PLOTS:-"$OUT/*.pdf"}
submit_job PLOT_TESTS "" "REVISION/PLOT_TESTS$TAG" "${RES:-$CPU_SMALL_ARGS}" "${TIME:-00:30:00}" \
    revision-analysis -o "$OUT" plot-tests \
    --coverage-dir "RESULTS/REVISION/COVERAGE_C1D1S1/ANALYSIS$TAG" --cmb-retained-dir "RESULTS/REVISION/CMB_RETAINED$TAG"
