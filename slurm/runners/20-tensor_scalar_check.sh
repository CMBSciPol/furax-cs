#!/bin/bash
# Sect. 4.4: input r of the published kmeans_cr4d0s0 runs. The stored input CMB is compared
# pixel by pixel with CMBLensedWithTensors(r, seed 0) for r from 0 to 6e-3 (crN means
# r = N x 1e-3 in generate_maps.py). Reads the HF dataset offline.
source "$(dirname "$0")/_revision_common.sh"
GOAL="Sect. 4.4: input r of the cr4d0s0 runs (HF check)"
submit_job CHECK_CMB_R "" REVISION/CHECK_CMB_R "${RES:-$CPU_SMALL_ARGS}" "${TIME:-01:00:00}" \
    revision-analysis -o RESULTS/REVISION/CHECK_CMB_R check-cmb-r
