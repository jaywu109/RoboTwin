#!/usr/bin/env bash

# Usage: bash evaluate_checkpoints_fast.sh <variant_path> [task_name] [task_config]
# Example: bash evaluate_checkpoints_fast.sh outputs/smolvla_lora_all_adjust_bottle adjust_bottle demo_clean

VARIANT_PATH=$1
TASK_NAME=${2:-"adjust_bottle"}
TASK_CONFIG=${3:-"demo_clean"}

if [ -z "$VARIANT_PATH" ]; then
    echo "Usage: $0 <variant_path> [task_name] [task_config]"
    exit 1
fi

# Convert to absolute path
if [[ "$VARIANT_PATH" != /* ]]; then
    VARIANT_PATH="$(pwd)/$VARIANT_PATH"
fi

# Configuration
export PYTHONWARNINGS="ignore"
CONDA_ENV_DIR="/scratch/general/vast/u1591617/conda/envs/RoboTwin_smol"
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/usr/lib/x86_64-linux-gnu
module load gcc/13.1.0
PYTHON_EXE="$CONDA_ENV_DIR/bin/python3"
SEED_FILE="$(pwd)/eval_result/seeds/${TASK_NAME}/${TASK_CONFIG}.json"

# Log configuration
VARIANT_NAME=$(basename "$VARIANT_PATH")
LOG_DIR="$(pwd)/eval_result/logs"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/${VARIANT_NAME}_${TASK_NAME}_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG_FILE") 2>&1
echo "Logging to $LOG_FILE"

# Detect steps and filter range [6000, 27000]
ALL_STEPS=($(ls ${VARIANT_PATH}/checkpoints/ | sort -n))
STEPS=()
for s in "${ALL_STEPS[@]}"; do
    # Skip non-numeric directories like 'last'
    if [[ ! "$s" =~ ^[0-9]+$ ]]; then
        continue
    fi
    VAL=$((10#$s)) # Convert to number handling leading zeros
    if [ "$VAL" -ge 18000 ] && [ "$VAL" -le 27000 ]; then
        STEPS+=("$s")
    fi
done
echo "Filtered checkpoints: ${STEPS[@]}"

# Determine Policy and Environment
if [[ "$VARIANT_NAME" == *"smolvla"* ]]; then
    POLICY_NAME="policy.lerobot_smolvla.deploy_policy"
    CONDA_ENV_DIR="/scratch/general/vast/u1591617/conda/envs/RoboTwin_smol"
else
    POLICY_NAME="policy.lerobot_pi05.deploy_policy"
    CONDA_ENV_DIR="/scratch/general/vast/u1591617/conda/envs/RoboTwin"
fi

export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/usr/lib/x86_64-linux-gnu
module load gcc/13.1.0
PYTHON_EXE="$CONDA_ENV_DIR/bin/python3"
export PATH="${CONDA_ENV_DIR}/bin:${PATH}"
SEED_FILE="$(pwd)/eval_result/seeds/${TASK_NAME}/${TASK_CONFIG}.json"
echo "--------------------------------------------------------"
echo "Starting Multi-Checkpoint Evaluation (Fast Mode)"
echo "Variant: $VARIANT_NAME"
echo "Task: $TASK_NAME"
echo "Checkpoints: ${STEPS[@]}"
echo "--------------------------------------------------------"

"$PYTHON_EXE" script/eval_multi_checkpoints.py \
    --variant_path "$VARIANT_PATH" \
    --steps "${STEPS[@]}" \
    --task_name "$TASK_NAME" \
    --task_config "$TASK_CONFIG" \
    --policy_name "$POLICY_NAME" \
    --test_num 50 \
    --num_workers 10 \
    --seed_file "$SEED_FILE" \
    --eval_video_log False

echo "--------------------------------------------------------"
echo "Evaluation sequence finished."
