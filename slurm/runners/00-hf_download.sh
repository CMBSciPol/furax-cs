#!/bin/bash
# Download, on a node WITH internet (the Jean Zay login node, not a compute node), the parts
# of the HF dataset ASKabalan/furax-cs-results read by the revision reanalyses (16-20).
# Jobs read them offline from the same HF_HOME (snapshot_download(..., local_files_only=True)
# with the same patterns: keep this list identical to HF_ALLOW/HF_IGNORE in r_analysis/revision.py).
set -euo pipefail
export HF_HOME=${HF_HOME:-$SCRATCH/hf_home}
REPO=ASKabalan/furax-cs-results
echo "HF_HOME=$HF_HOME"

hf download "$REPO" --repo-type dataset \
    --include "raw/c1d1s1/sweeps/BDXXX_TD500_BS500/*" \
    --include "raw/c1d1s1/sweeps/BD10000_TDXXX_BS500/*" \
    --include "raw/c1d1s1/sweeps/BD10000_TD500_BSXXX/*" \
    --include "raw/c1d1s1/sweeps/BD10000_TD3500_BSXXX/*" \
    --include "raw/c1d1s1/sweeps/BD10000_TDXXX_BS300/*" \
    --include "raw/c1d1s1/best/*" \
    --include "raw/c1d1s1/best_submitted/*" \
    --include "raw/c1d1s1/multires/ptep1_*" \
    --include "raw/d0s0_r3e-3/paper/kmeans_*" \
    --exclude "*.bk.npz" --exclude "*/traces/*"
