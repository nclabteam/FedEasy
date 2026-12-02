#!/bin/bash
# Run every strategy with every seed using one config file.
#
# Usage (from anywhere):  bash scripts/run_experiments.sh
# Edit the variables below (CONFIG_FILE, OUT_DIR and PYTHON can also be set from the environment).
#
# Outputs: <OUT_DIR>/<date>/<strategy>/<data_type>/<run>/
# Logs:    <OUT_DIR>/<date>/logs/<strategy>_seed<seed>.log

# ----------------------------- settings -----------------------------
CONFIG_FILE="${CONFIG_FILE:-./configs/fedmeanstd.yaml}"   # same config for all runs so results are comparable
OUT_DIR="${OUT_DIR:-./out/fedmeanstd-test}"                            # base output dir (overrides common.out_dir)
PYTHON="${PYTHON:-python}"                             # e.g. /data/MAK/envs/venv-fedeasy/bin/python

# Names must match the class names in mak/strategies (case-sensitive):
# FedAvg FedProx FedAvgM FedOpt FedAdam FedMedian FedLaw PowD Scaffold FedNova FedTVD FedLBW FedCSGA FedMeanStd
strategies=(FedAvg FedMeanStd)
seeds=(14 72 110)
# --------------------------------------------------------------------

cd "$(dirname "$0")/.." || exit 1   # run from the repo root

extra_args=(--out_dir="$OUT_DIR")
EXP_DIR="$OUT_DIR/$(date +%F)"
LOG_DIR="$EXP_DIR/logs"
mkdir -p "$LOG_DIR"

failed=()
for strategy in "${strategies[@]}"; do
    for seed in "${seeds[@]}"; do
        log_file="$LOG_DIR/${strategy}_seed${seed}.log"
        echo "[$(date '+%F %T')] Running strategy=$strategy seed=$seed  (log: $log_file)"
        if ! "$PYTHON" main.py --config="$CONFIG_FILE" --strategy="$strategy" --seed="$seed" "${extra_args[@]}" \
                > "$log_file" 2>&1; then
            echo "    FAILED: strategy=$strategy seed=$seed (see $log_file)"
            failed+=("$strategy/seed$seed")
        fi
    done
done

echo "[$(date '+%F %T')] All runs finished. Results in $EXP_DIR"
if [ ${#failed[@]} -gt 0 ]; then
    echo "Failed runs: ${failed[*]}"
    exit 1
fi
