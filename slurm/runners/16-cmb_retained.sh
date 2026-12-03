#!/bin/bash
# Referee 1, major comment 3: the Table 2 selection of the c1d1s1 1D sweeps redone with a
# B-mode-only CMB (r = 0 and r = 3e-3) added to the reconstructed maps, for 100 CMB
# realisations; r of the selected configuration with the CMB retained. Reads the HF dataset
# offline (run 00-hf_download.sh first).
source "$(dirname "$0")/_revision_common.sh"
GOAL="R1-M3: selection with the CMB retained (HF reanalysis)"
OUT=${OUT:-RESULTS/REVISION/CMB_RETAINED}   # e.g. CMB_RETAINED_INJTPL with FURAX_CS_R_TEMPLATE=injection
submit_job CMB_RETAINED "" "REVISION/${OUT##*/}" "${RES:-$CPU_ARGS}" "${TIME:-20:00:00}" \
    revision-analysis -o "$OUT" cmb-retained \
    --r-values 0 0.003 --n-cmb "${N_CMB:-100}"
