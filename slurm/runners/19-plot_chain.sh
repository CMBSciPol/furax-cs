#!/bin/bash
# Referee 1, minor comment 10: Fig. 7 (bias-variance chain, low-latitude region) regenerated
# from the HF c1d1s1 runs with the axis label Var(Q) + Var(U). The lower panel is the
# least-squares amplitude of the r = 1 tensor template fitted to C_ell^syst over ell = 2-129,
# the definition that reproduces the published points (thesis_chain.csv, decoded from the
# published figure, 0.0002 dex rms).
source "$(dirname "$0")/_revision_common.sh"
PLOTS=${PLOTS:-"RESULTS/REVISION/PLOT_CHAIN/variance_vs_residual_r_total.pdf"}
GOAL="R1-m10: Fig. 7 with the Var(Q)+Var(U) label (HF reanalysis)"
submit_job PLOT_CHAIN "" REVISION/PLOT_CHAIN "${RES:-$CPU_SMALL_ARGS}" "${TIME:-02:00:00}" \
    revision-analysis -o RESULTS/REVISION/PLOT_CHAIN plot-chain --region GAL060 \
    --reference-csv "${REFERENCE_CSV:-revision_inputs/thesis_chain.csv}" --r-sys r_sys_lsq
