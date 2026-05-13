#!/usr/bin/env bash

# Usage: bash generate_seeds_multi.sh "task1,task2" demo_clean 0 50

TASKS=${1:-"beat_block_hammer"}
TASK_CONFIG=${2:-"demo_clean"}
GPU=${3:-"0"}
TEST_NUM=${4:-50}

PROJECT_ROOT=$(pwd)
export CUDA_VISIBLE_DEVICES=${GPU}
export PYTHONPATH="${PROJECT_ROOT}/lerobot_4.4/src:${PYTHONPATH:-}"

CONDA_ENV_DIR="/scratch/general/vast/u1591617/conda/envs/RoboTwin"
export PATH="${CONDA_ENV_DIR}/bin:${PATH}"
PYTHON_EXE="${CONDA_ENV_DIR}/bin/python3"

module load gcc/13.1.0

echo "Running Sequential Multi-Task Seed Generation"
echo "Tasks: ${TASKS}"
echo "Config: ${TASK_CONFIG}"
echo "GPU: ${GPU}"
echo "Seeds per task: ${TEST_NUM}"

$PYTHON_EXE script/generate_seeds_multi.py \
    --tasks "${TASKS}" \
    --task_config "${TASK_CONFIG}" \
    --test_num "${TEST_NUM}" \
    --start_seed 100000
