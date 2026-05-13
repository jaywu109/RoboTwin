#!/usr/bin/env bash

# Usage: bash evaluate_checkpoints.sh <variant_path> [task_name] [task_config]
# Example: bash evaluate_checkpoints.sh outputs/pi05_lora_adjust_bottle adjust_bottle demo_clean

VARIANT_PATH=$1
TASK_NAME=${2:-"adjust_bottle"}
TASK_CONFIG=${3:-"demo_clean"}

if [ -z "$VARIANT_PATH" ]; then
    echo "Usage: $0 <variant_path> [task_name] [task_config]"
    exit 1
fi

# Convert to absolute path if necessary
if [[ "$VARIANT_PATH" != /* ]]; then
    VARIANT_PATH="$(pwd)/$VARIANT_PATH"
fi

STEPS=("012000" "015000" "018000" "021000" "024000" "027000" "030000" )
SUMMARY_FILE="summary_$(basename $VARIANT_PATH).txt"

echo "Evaluating Checkpoints for: $VARIANT_PATH" | tee $SUMMARY_FILE
echo "Step | Success Rate" | tee -a $SUMMARY_FILE
echo "-------------------" | tee -a $SUMMARY_FILE

for STEP in "${STEPS[@]}"; do
    CKPT_PATH="${VARIANT_PATH}/checkpoints/${STEP}/pretrained_model"
    VARIANT_NAME=$(basename $VARIANT_PATH)
    EVAL_SAVE_PATH="eval_result/${TASK_NAME}/${VARIANT_NAME}/${STEP}"
    
    if [ ! -d "$CKPT_PATH" ]; then
        echo "Checkpoint $STEP not found at $CKPT_PATH, skipping..." | tee -a $SUMMARY_FILE
        continue
    fi

    # Decide which evaluation script to use based on variant name
    if [[ "$VARIANT_NAME" == *"smolvla"* ]]; then
        EVAL_SCRIPT="eval_smolvla_parallel.sh"
    else
        # Default to Pi0.5 or other LeRobot models
        EVAL_SCRIPT="eval_pi_05_parallel.sh"
    fi

    echo "Evaluating $VARIANT_NAME step $STEP using $EVAL_SCRIPT..."
    
    # Run evaluation with explicit save path
    bash $EVAL_SCRIPT $TASK_NAME $TASK_CONFIG $CKPT_PATH 0 50 10 --eval_save_path $EVAL_SAVE_PATH --eval_video_log False
    
    # Read the result from the fixed location
    RESULT_FILE="${EVAL_SAVE_PATH}/_result.txt"
    if [ -f "$RESULT_FILE" ]; then
        SUCCESS_RATE=$(grep "Success Rate:" "$RESULT_FILE" | awk '{print $3}')
    else
        SUCCESS_RATE="Error/Unknown"
    fi
    
    echo "$STEP | $SUCCESS_RATE" | tee -a $SUMMARY_FILE
done

echo "-------------------" | tee -a $SUMMARY_FILE
echo "Evaluation complete. Summary saved to $SUMMARY_FILE"
