#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
FLUID_PYTHON="${FLUID_PYTHON:-${PYTHON_BIN}}"
ASSETS_DIR="${ASSETS_DIR:-${REPO_ROOT}/datasets/sim_pour/assets}"
CKPT_DIR="${CKPT_DIR:-${REPO_ROOT}/checkpoints/sim_pour}"
TOKENIZER_PATH="${TOKENIZER_PATH:-${REPO_ROOT}/checkpoints/paligemma_tokenizer.model}"
OUTPUT_DIR="${OUTPUT_DIR:-${REPO_ROOT}/outputs/eval_sim_pour}"
SPLIT="${SPLIT:-val}"
DTYPE="${DTYPE:-bfloat16}"

export PYTHONPATH="${REPO_ROOT}/src:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false
export TORCHDYNAMO_DISABLE=1

exec "${PYTHON_BIN}" "${REPO_ROOT}/scripts/eval_sim_pour_paired.py" \
  --assets "${ASSETS_DIR}" \
  --checkpoint "${CKPT_DIR}" \
  --tokenizer "${TOKENIZER_PATH}" \
  --simulator-dir "${REPO_ROOT}/simulators/mujoco_pour" \
  --fluid-python "${FLUID_PYTHON}" \
  --split "${SPLIT}" \
  --dtype "${DTYPE}" \
  --output "${OUTPUT_DIR}" \
  "$@"
