#!/bin/bash
# Referee 1, minor comment 8: r + sigma(r) against sqrt(r^2 + sigma^2(r)) along the c1d1s1 1D
# sweeps, with the patch count selected by each metric. Reads the HF dataset offline.
source "$(dirname "$0")/_revision_common.sh"
GOAL="R1-m8: linear vs quadrature metric (HF reanalysis)"
OUT=${OUT:-RESULTS/REVISION/METRIC_COMPARE}   # e.g. METRIC_COMPARE_INJTPL with FURAX_CS_R_TEMPLATE=injection
submit_job METRIC_COMPARE "" "REVISION/${OUT##*/}" "${RES:-$CPU_SMALL_ARGS}" "${TIME:-05:00:00}" \
    revision-analysis -o "$OUT" metric-compare
