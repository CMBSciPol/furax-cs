#!/bin/bash
# Sect. 4.4: is the CMB injected in the crN skies the one the likelihood on r assumes?
# Templates of the likelihood (CAMB, nt from the consistency relation at r = 1) against the
# spectra generate_custom_cmb draws the crN skies from (nt = 0): r̂ of 100 full-sky noise-free
# maps per input r, and of the Sect. 4.4 snapshots (output of 21-tensor_scalar_cr3.sh).
source "$(dirname "$0")/_revision_common.sh"
GOAL="Sect. 4.4: injected CMB against the templates of the likelihood on r"
OUT=RESULTS/REVISION/INJECTION_CHECK
PLOTS=${PLOTS:-"$OUT/injection_check.pdf"}
submit_job INJECTION_CHECK "" REVISION/INJECTION_CHECK "${RES:-$CPU_SMALL_ARGS}" "${TIME:-01:00:00}" \
    revision-analysis -o "$OUT" injection-check --r-values 3e-3 4e-3 --n-seeds 100 \
    --snap-dir RESULTS/REVISION/TENSOR_TO_SCALAR_CR3/SNAP
