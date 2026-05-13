#!/usr/bin/env bash

# Example usage:
# bash eval_smolvla_parallel.sh adjust_bottle demo_clean outputs/smolvla_lora_all_adjust_bottle_test/checkpoints/030000/pretrained_model 0 10 5

TASK_NAME=${1:-"adjust_bottle"}
TASK_CONFIG=${2:-"demo_clean"}
PRETRAINED_PATH=${3:-"outputs/smolvla_lora_all_adjust_bottle_test/checkpoints/030000/pretrained_model"}
GPU=${4:-"0"}
TEST_NUM=${5:-10}
NUM_WORKERS=${6:-5}

# Handle seed file and remaining flags
SEED_FILE="eval_result/seeds/${TASK_NAME}/${TASK_CONFIG}.json"
REMAINING_ARGS=()

# If 7th arg exists and doesn't start with --, it's the seed file
if [[ -n "$7" && "$7" != --* ]]; then
    SEED_FILE="$7"
    REMAINING_ARGS=("${@:8}")
else
    REMAINING_ARGS=("${@:7}")
fi

PROJECT_ROOT=$(pwd)
if [[ "$PRETRAINED_PATH" != /* ]]; then
    PRETRAINED_PATH="$PROJECT_ROOT/$PRETRAINED_PATH"
fi
if [[ "$SEED_FILE" != /* ]]; then
    SEED_FILE="$PROJECT_ROOT/$SEED_FILE"
fi

export CUDA_VISIBLE_DEVICES=$GPU
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/usr/lib/x86_64-linux-gnu
export PYTHONPATH="${PROJECT_ROOT}/lerobot_4.4/src:${PYTHONPATH:-}"

# USE THE SMOL ENV
CONDA_ENV_DIR="/scratch/general/vast/u1591617/conda/envs/RoboTwin_smol"
export PATH="${CONDA_ENV_DIR}/bin:${PATH}"
PYTHON_EXE="${CONDA_ENV_DIR}/bin/python3"

module load gcc/13.1.0

echo "Running Parallel Evaluation for SmolVLA Policy"
echo "Task Name: $TASK_NAME"
echo "Task Config: $TASK_CONFIG"
echo "Rollouts: $TEST_NUM"
echo "Workers: $NUM_WORKERS"
echo "Pretrained Path: $PRETRAINED_PATH"
echo "GPU ID: $GPU"

$PYTHON_EXE script/eval_policy_parallel.py \
    --task_name $TASK_NAME \
    --task_config $TASK_CONFIG \
    --ckpt_setting None \
    --policy_name policy.lerobot_smolvla.deploy_policy \
    --test_num $TEST_NUM \
    --num_workers $NUM_WORKERS \
    --pretrained_path $PRETRAINED_PATH \
    --seed_file $SEED_FILE \
    "${REMAINING_ARGS[@]}"
