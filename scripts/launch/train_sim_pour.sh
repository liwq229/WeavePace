#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
# Paper default: 4 nodes x 8 GPUs (global batch 512). For single-node 8-GPU training, pass NNODES=1.
NNODES="${NNODES:-${WORLD_SIZE:-4}}"
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
NODE_RANK="${NODE_RANK:-${RANK:-0}}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-29583}"
WORLD_TOTAL=$((NNODES * NPROC_PER_NODE))

ASSETS_DIR="${ASSETS_DIR:-${REPO_ROOT}/datasets/sim_pour/assets}"
PI05_WEIGHT_PATH="${PI05_WEIGHT_PATH:?Set PI05_WEIGHT_PATH to pretrained pi05_base_pytorch directory}"
TOKENIZER_PATH="${TOKENIZER_PATH:-${REPO_ROOT}/checkpoints/paligemma_tokenizer.model}"
OUTPUT_DIR="${OUTPUT_DIR:-${REPO_ROOT}/runs/weavepace_sim_pour}"

export PYTHONPATH="${REPO_ROOT}/src:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false
export TORCHDYNAMO_DISABLE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"

# Clear inherited distributed env vars before invoking torchrun.
unset RANK WORLD_SIZE LOCAL_RANK GROUP_RANK ROLE_RANK GROUP_WORLD_SIZE WORLD_RANK

exec "${PYTHON_BIN}" -m torch.distributed.run \
  --nnodes="${NNODES}" \
  --nproc_per_node="${NPROC_PER_NODE}" \
  --node_rank="${NODE_RANK}" \
  --master_addr="${MASTER_ADDR}" \
  --master_port="${MASTER_PORT}" \
  "${REPO_ROOT}/scripts/train_sim_pour.py" \
  --assets "${ASSETS_DIR}" \
  --base "${PI05_WEIGHT_PATH}" \
  --tokenizer "${TOKENIZER_PATH}" \
  --output "${OUTPUT_DIR}" \
  --expected-world-size "${WORLD_TOTAL}" \
  --microbatch "${MICROBATCH:-16}" \
  --global-batch "${GLOBAL_BATCH:-512}" \
  --steps "${STEPS:-15000}" \
  --warmup "${WARMUP:-500}" \
  --lr "${LR:-5e-5}" \
  --seed "${SEED:-7}" \
  "$@"
