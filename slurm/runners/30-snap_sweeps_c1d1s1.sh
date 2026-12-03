#!/bin/bash
# HF reorganisation, data/c1d1s1/sweeps: snapshot of each c1d1s1 sweep of the paper (runner 03),
# from the run folders on HF, with the current r_analysis (Figs 1, 7, 8a-c of the revised paper).
# One snap per sweep folder and one key per run folder (region in the key), so a configuration
# that several sweeps share is never merged across folders. The systematic maps are cached in
# the run folders (W_D_FG_0), so the snaps read the HF cache and write nothing into it.
# The two BD4000 sweeps are not in 00-hf_download.sh: download them first on the login node,
#   hf download ASKabalan/furax-cs-results --repo-type dataset \
#       --include "raw/c1d1s1/sweeps/BD4000_TD10_BSXXX/*" \
#       --include "raw/c1d1s1/sweeps/BD4000_TDXXX_BS10/*" --exclude "*.bk.npz" --exclude "*/traces/*"
source "$(dirname "$0")/_revision_common.sh"
GOAL="HF data/c1d1s1/sweeps: snapshots of the c1d1s1 sweeps"
HF_RAW="$HF_HOME/hub/datasets--ASKabalan--furax-cs-results/snapshots/$(cat "$HF_HOME/hub/datasets--ASKabalan--furax-cs-results/refs/main")/raw"
OUT=RESULTS/REVISION/SWEEPS_C1D1S1
SWEEPS=${SWEEPS:-"BDXXX_TD500_BS500 BD10000_TDXXX_BS500 BD10000_TD500_BSXXX BD10000_TD3500_BSXXX BD10000_TDXXX_BS300 BD4000_TD10_BSXXX BD4000_TDXXX_BS10"}

for SWEEP in $SWEEPS; do
    submit_job "SNAP_SWEEP_${SWEEP}" "" "REVISION/SWEEPS_C1D1S1/${SWEEP}" "$V100_ARGS" "${TIME:-02:00:00}" \
        r_analysis snap -r 'BD(\d+)_TD(\d+)_BS(\d+)_GAL0([246])0' -ird "$HF_RAW/c1d1s1/sweeps/$SWEEP/" \
        --sky c1d1s1 --no-images --max-size 10 -mi 2000 -s optax_lbfgs --linear-solver block -n 64 -i LiteBIRD \
        -o "$OUT/${SWEEP}.parquet"
done
