#!/usr/bin/env bash

# Example usage:
# bash eval_lerobot_fast.sh generate_seeds adjust_bottle aloha-agilex_clean_50
# bash eval_lerobot_fast.sh eval_with_seeds adjust_bottle aloha-agilex_clean_50 outputs/pi05_full_adjust_bottle/checkpoints/last/pretrained_model

MODE=${1:-"standard"} # standard, generate_seeds, eval_with_seeds
TASK_NAME=${2:-"adjust_bottle"}
TASK_CONFIG=${3:-"aloha-agilex_clean_50"}
PRETRAINED_PATH=${4:-"outputs/pi05_full_adjust_bottle/checkpoints/last/pretrained_model"}
GPU=${5:-"0"}
TEST_NUM=${6:-50}

PROJECT_ROOT=$(pwd)
if [[ "$PRETRAINED_PATH" != /* && "$MODE" != "generate_seeds" ]]; then
    PRETRAINED_PATH="$PROJECT_ROOT/$PRETRAINED_PATH"
fi

echo "Running Optimized Evaluation for LeRobot Policy"
echo "Mode: ${MODE}"
echo "Task Name: ${TASK_NAME}"
echo "Task Config: ${TASK_CONFIG}"
echo "Rollouts: ${TEST_NUM}"
if [[ "$MODE" != "generate_seeds" ]]; then
    echo "Pretrained Path: ${PRETRAINED_PATH}"
fi
echo "GPU ID: ${GPU}"

export CUDA_VISIBLE_DEVICES=${GPU}
export PYTHONPATH="${PROJECT_ROOT}/lerobot_4.4/src:${PYTHONPATH:-}"

CONDA_ENV_DIR="/scratch/general/vast/u1591617/conda/envs/RoboTwin"
export PATH="${CONDA_ENV_DIR}/bin:${PATH}"
PYTHON_EXE="${CONDA_ENV_DIR}/bin/python3"

module load gcc/13.1.0

# Define seed file path
SEED_FILE="${PROJECT_ROOT}/eval_result/seeds/${TASK_NAME}/${TASK_CONFIG}.json"

# export TORCH_CUDA_ARCH_LIST="8.0;8.6;8.9;9.0+PTX"

$PYTHON_EXE script/eval_policy_fast.py \
    --config policy/lerobot_pi05/deploy_policy.yml \
    --mode "${MODE}" \
    --test_num "${TEST_NUM}" \
    --seed_file "${SEED_FILE}" \
    --overrides \
    --policy_name lerobot_pi05.deploy_policy \
    --task_name "${TASK_NAME}" \
    --task_config "${TASK_CONFIG}" \
    --pretrained_path "${PRETRAINED_PATH}" \
    --pi0_step 50 \
    "$@"
