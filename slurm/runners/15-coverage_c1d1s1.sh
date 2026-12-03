#!/bin/bash
# Referee 2, comment 1: coverage test on c1d1s1 for the selected configuration (Table 2) and
# the multi-resolution configuration (Table 3). Noise seeds 0-139 in blocks of 20: seeds 0-39
# give the statistical-residual model, seeds 40-139 are the independent test realisations, to
# which independent B-mode-only CMB realisations with r = 0 and r = 3e-3 are added.
#   Trial:  MASKS=GAL020 SS_LIST=0 CONFIGS=kmeans RES="$V100_DEV_ARGS" TIME=02:00:00 NO_ANALYSIS=1 ./15-coverage_c1d1s1.sh
#   Table 3 with K_bd = 7500 in GAL040: CONFIGS=kmeans PC_GAL040="7500 500 150" TAG_GAL040=TABLE3_BD7500 TIME=02:00:00 ANA_TAG=_BD7500 ./15-coverage_c1d1s1.sh
source "$(dirname "$0")/_revision_common.sh"
GOAL="R2-1: coverage test (c1d1s1, Table 2 and multi-resolution)"

SKY=c1d1s1
OUT=RESULTS/REVISION/COVERAGE_C1D1S1
MASKS=${MASKS:-"GAL020 GAL040 GAL060"}
SS_LIST=${SS_LIST:-"0 20 40 60 80 100 120"}
NS=20
CONFIGS=${CONFIGS:-"kmeans multires"}
RES=${RES:-$V100_ARGS}
TIME=${TIME:-05:00:00}
FIT="-s ADABK0 -mi ${MAX_ITER:-15000} --rtol 1e-18 --atol 1e-18 --cooldown 50 --linear-solver block"
declare -A PC=([GAL020]="7000 300 300" [GAL040]="${PC_GAL040:-9629 500 150}" [GAL060]="9685 2500 150")   # Table 2
# run-name tag per region: TAG_GAL040=TABLE3_BD7500 with PC_GAL040="7500 500 150" (Table 3 of the revision)
declare -A TAG=([GAL020]=TABLE2 [GAL040]=${TAG_GAL040:-TABLE2} [GAL060]=TABLE2)
declare -A UD=([GAL020]="64 0 2" [GAL040]="64 4 2" [GAL060]="64 8 4")                      # Table 3

declare -A IDS DIRS
for CONF in $CONFIGS; do
    for MASK in $MASKS; do
        for SS in $SS_LIST; do
            if [ "$CONF" = kmeans ]; then
                NAME="kmeans_${SKY}_${TAG[$MASK]}_${MASK}_ss${SS}"; DIR="$OUT/KMEANS"
                CMD="kmeans-model -n 64 -ns $NS -ss $SS -nr 1.0 -pc ${PC[$MASK]} -tag $SKY -m $MASK -i LiteBIRD $FIT --name $NAME -o $DIR"
            else
                NAME="ptep_${SKY}_MULTIRES_${MASK}_ss${SS}"; DIR="$OUT/MULTIRES"
                CMD="ptep-model -n 64 -ns $NS -ss $SS -nr 1.0 -ud ${UD[$MASK]} -tag $SKY -m $MASK -i LiteBIRD $FIT --name $NAME -o $DIR"
            fi
            DIRS[$CONF]+=" $DIR/$NAME"
            [ -f "$DIR/$NAME/best_params.npz" ] && { echo "Skipping $NAME (done)"; continue; }
            IDS[$CONF]+=" $(submit_job "COV_${CONF}_${MASK}_ss${SS}" "" "REVISION/COVERAGE/${NAME}" "$RES" "$TIME" $CMD)"
        done
    done
done

[ -n "${NO_ANALYSIS:-}" ] && exit 0
for CONF in $CONFIGS; do
    # ANA_TAG (e.g. _INJTPL with FURAX_CS_R_TEMPLATE=injection) writes to ANALYSIS$ANA_TAG
    submit_job "COV_ANA_${CONF}" "$(afterok ${IDS[$CONF]})" "REVISION/COVERAGE/analysis_${CONF}${ANA_TAG:-}" "$V100_ARGS" 05:00:00 \
        revision-analysis -o "$OUT/ANALYSIS${ANA_TAG:-}" coverage --label "${CONF}_${SKY}" --run-dirs ${DIRS[$CONF]} \
        --model-seeds 0 40 --test-seeds 40 140 --r-values 0 0.003 --linear-solver block
done
