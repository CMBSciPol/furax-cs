#!/bin/bash
# Shared settings of the RASTI-26-149 revision runners (12-21). Source it from a runner.
#
# RUN_LOCALLY: true (run the command here), false (sbatch), dryrun (print only)
RUN_LOCALLY=${RUN_LOCALLY:-false}

# Jean Zay resources, project rzt (one process per job; CPUs at the per-GPU share)
V100_ARGS=${V100_ARGS:-"--account=rzt@v100 -C v100-32g --qos=qos_gpu-t3 --nodes=1 --ntasks-per-node=1 --gres=gpu:1 --cpus-per-task=10 --hint=nomultithread"}
V100_DEV_ARGS=${V100_DEV_ARGS:-"--account=rzt@v100 -C v100-32g --qos=qos_gpu-dev --nodes=1 --ntasks-per-node=1 --gres=gpu:1 --cpus-per-task=10 --hint=nomultithread"}
H100_ARGS=${H100_ARGS:-"--account=rzt@h100 -C h100 --qos=qos_gpu_h100-t3 --nodes=1 --ntasks-per-node=1 --gres=gpu:1 --cpus-per-task=24 --hint=nomultithread"}
H100_DEV_ARGS=${H100_DEV_ARGS:-"--account=rzt@h100 -C h100 --qos=qos_gpu_h100-dev --nodes=1 --ntasks-per-node=1 --gres=gpu:1 --cpus-per-task=24 --hint=nomultithread"}
CPU_ARGS=${CPU_ARGS:-"--account=rzt@cpu --partition=cpu_p1 --qos=qos_cpu-t3 --nodes=1 --ntasks-per-node=1 --cpus-per-task=40 --hint=nomultithread"}
CPU_SMALL_ARGS=${CPU_SMALL_ARGS:-"--account=rzt@cpu --partition=cpu_p1 --qos=qos_cpu-t3 --nodes=1 --ntasks-per-node=1 --cpus-per-task=10 --hint=nomultithread"}

# Compute nodes have no internet: the HF dataset is read from this cache, filled on the
# login node by 00-hf_download.sh with the same HF_HOME.
export HF_HOME=${HF_HOME:-$SCRATCH/hf_home}
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export PYTHONUNBUFFERED=1

if [ "$RUN_LOCALLY" = false ] && [ -z "$SLURM_SCRIPT" ]; then
    echo "Error: SLURM_SCRIPT environment variable is not set."; exit 1
fi
mkdir -p SLURM_LOGS

# submit_job JOB_NAME "DEP_ARGS" RUN_NAME "RESOURCE_ARGS" TIME cmd...
# Prints the job id (0 when run locally or in dryrun). PLOTS="pattern ..." (paths or globs
# relative to the submission folder) are attached to the "Job finished" email (runner -p).
submit_job() {
    local job_name="$1" dep_args="$2" run_name="$3" res="$4" time_limit="$5"; shift 5
    local plots=() plot_args=() p
    read -r -a plots <<< "${PLOTS:-}"   # read does not expand the globs
    for p in "${plots[@]}"; do plot_args+=(-p "$p"); done
    if [ "$RUN_LOCALLY" = true ]; then
        "$@" >&2; echo 0
    elif [ "$RUN_LOCALLY" = dryrun ]; then
        echo "[dryrun] $job_name | $res --time=$time_limit ${dep_args:-} | $*" >&2; echo 0
    else
        sbatch $res --time="$time_limit" --job-name="$job_name" $dep_args \
            --output=SLURM_LOGS/%x_%j.out --error=SLURM_LOGS/%x_%j.err \
            "$SLURM_SCRIPT" -g "${GOAL:-RASTI revision}" "${plot_args[@]}" "$run_name" "$@" | awk '{print $NF}'
    fi
}

# afterok dependency on a list of job ids (ignores the 0 of local and dryrun modes)
afterok() {
    local ids
    ids=$(printf '%s\n' "$@" | grep -v '^0$' | paste -sd: -)
    [ -n "$ids" ] && echo "--dependency=afterok:$ids" || echo ""
}
