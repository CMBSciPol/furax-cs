#!/bin/bash
# B-power transfer of the region masks and of their union for the f_sky pseudo-C_ell estimator
# of the paper, from B-mode-only CMB realisations (r = 0 and 3e-3), and the r of CMB alone.
# Isolates the effect of the mask on the likelihood on r when the CMB is kept in the maps
# (Referee 1, major comment 3; Referee 2, comment 1).
source "$(dirname "$0")/_revision_common.sh"
GOAL="CMB B-power transfer of the masks (f_sky estimator)"
submit_job CMB_TRANSFER "" REVISION/CMB_TRANSFER "${RES:-$CPU_SMALL_ARGS}" "${TIME:-02:00:00}" \
    revision-analysis -o RESULTS/REVISION/CMB_TRANSFER cmb-transfer --r-values 0 0.003 --n-real "${N_REAL:-200}"
