#!/usr/bin/env bash

# Example usage:
# bash eval_lerobot.sh adjust_bottle aloha-agilex_clean_50 outputs/pi05_full_adjust_bottle/checkpoints/last/pretrained_model

TASK_NAME=${1:-"adjust_bottle"}
TASK_CONFIG=${2:-"aloha-agilex_clean_50"}
PRETRAINED_PATH=${3:-"outputs/pi05_full_adjust_bottle/checkpoints/last/pretrained_model"}
GPU=${4:-"0"}

# Get absolute path for pretrained_model
PROJECT_ROOT=$(pwd)
if [[ "$PRETRAINED_PATH" != /* ]]; then
    PRETRAINED_PATH="$PROJECT_ROOT/$PRETRAINED_PATH"
fi

echo "Running Evaluation for LeRobot Policy"
echo "Task Name: ${TASK_NAME}"
echo "Task Config: ${TASK_CONFIG}"
echo "Pretrained Path: ${PRETRAINED_PATH}"
echo "GPU ID: ${GPU}"

export CUDA_VISIBLE_DEVICES=${GPU}

# Use the python from RoboTwin environment since it has SAPIEN
# but make sure lerobot_4.4/src is in PYTHONPATH
export PYTHONPATH="${PROJECT_ROOT}/lerobot_4.4/src:${PYTHONPATH:-}"

CONDA_ENV_DIR="/scratch/general/vast/u1591617/conda/envs/RoboTwin"
export PATH="${CONDA_ENV_DIR}/bin:${PATH}"
PYTHON_EXE="${CONDA_ENV_DIR}/bin/python3"

# Load newer GCC to allow Curobo JIT compilation
module load gcc/13.1.0

# Prevent PyTorch from passing unsupported 'compute_120' to nvcc 12.5
# Adding +PTX ensures forward compatibility with Blackwell GPUs
# export TORCH_CUDA_ARCH_LIST="8.0;8.6;8.9;9.0+PTX"

# Note: we pass arguments using --override
$PYTHON_EXE script/eval_policy.py \
    --config policy/lerobot_pi05/deploy_policy.yml \
    --overrides \
    --policy_name lerobot_pi05.deploy_policy \
    --task_name "${TASK_NAME}" \
    --task_config "${TASK_CONFIG}" \
    --pretrained_path "${PRETRAINED_PATH}" \
    --pi0_step 50
