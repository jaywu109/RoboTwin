#!/usr/bin/env bash

# Base output directory
OUTPUT_BASE="/scratch/general/vast/u1591617/RoboTwin/outputs"
TASK_CONFIG="demo_clean"

# Log full wrapper output
LOG_DIR="$(pwd)/eval_result/logs"
mkdir -p "$LOG_DIR"
RUN_LOG="$LOG_DIR/$(basename "$0" .sh)_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$RUN_LOG") 2>&1
echo "Logging full run to $RUN_LOG"

# List of task directories (without base path)
TASKS=(
    "smolvla_lora_all_beat_block_hammer_new"
    "smolvla_lora_all_click_alarmclock_new"
    "smolvla_lora_all_open_laptop_new"
    "smolvla_lora_all_dump_bin_bigbin_new"
    "smolvla_lora_all_handover_block_new"
    "smolvla_lora_all_press_stapler_new"
    "smolvla_lora_all_place_shoe_new"
    "smolvla_lora_all_shake_bottle_new"
    "smolvla_lora_all_rotate_qrcode_new"        
)

echo "Starting evaluation loop for ${#TASKS[@]} tasks..."
echo "--------------------------------------------------------"

for TASK_DIR in "${TASKS[@]}"; do
    # Extract task name from folder name
    # Example: smolvla_lora_all_beat_block_hammer_new -> beat_block_hammer
    TASK_NAME=$(echo "$TASK_DIR" | sed 's/smolvla_lora_all_\(.*\)_new/\1/')
    
    FULL_PATH="${OUTPUT_BASE}/${TASK_DIR}"
    
    if [ ! -d "$FULL_PATH" ]; then
        echo "Warning: Directory not found: $FULL_PATH. Skipping..."
        continue
    fi

    echo "Evaluating Task: $TASK_NAME"
    echo "Path: $FULL_PATH"
    
    # Run the evaluation script
    bash ./evaluate_checkpoints_fast.sh "$FULL_PATH" "$TASK_NAME" "$TASK_CONFIG"
    
    echo "Finished Task: $TASK_NAME"
    echo "--------------------------------------------------------"
done

echo "All evaluations completed!"
