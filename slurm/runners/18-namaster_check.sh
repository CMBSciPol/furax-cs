#!/bin/bash
# Referee 2, comment 3: ranking of the c1d1s1 sweep configurations, the selected configuration
# and the multi-resolution configuration with a NaMaster pseudo-C_ell likelihood (apodised
# region masks, 20-multipole bands, no purification), against the f_sky likelihood. Needs the
# pseudocl extra.
source "$(dirname "$0")/_revision_common.sh"
GOAL="R2-3: NaMaster likelihood check (HF reanalysis)"
submit_job NAMASTER_CHECK "" REVISION/NAMASTER_CHECK "${RES:-$CPU_ARGS}" "${TIME:-20:00:00}" \
    revision-analysis -o RESULTS/REVISION/NAMASTER_CHECK namaster-check \
    --nlb "${NLB:-20}" --aposize "${APOSIZE:-2.0}" --apotype C2 --no-purify-b ${MAX_CONFIGS:+--max-configs $MAX_CONFIGS}
