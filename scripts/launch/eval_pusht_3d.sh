#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
DATA_DIR="${DATA_DIR:-${REPO_ROOT}/datasets/pusht_3d}"
CKPT_DIR="${CKPT_DIR:-${REPO_ROOT}/checkpoints/pusht_3d}"
TOKENIZER_PATH="${TOKENIZER_PATH:-${REPO_ROOT}/checkpoints/paligemma_tokenizer.model}"
OUTPUT_DIR="${OUTPUT_DIR:-${REPO_ROOT}/outputs/eval_pusht_3d}"
DTYPE="${DTYPE:-bfloat16}"

export PYTHONPATH="${REPO_ROOT}/src:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false
export TORCHDYNAMO_DISABLE=1

"${PYTHON_BIN}" "${REPO_ROOT}/scripts/eval_pusht_3d.py" \
  --stage prepare \
  --data "${DATA_DIR}" \
  --checkpoint "${CKPT_DIR}" \
  --tokenizer "${TOKENIZER_PATH}" \
  --output "${OUTPUT_DIR}" \
  --dtype "${DTYPE}" \
  "$@"

"${PYTHON_BIN}" "${REPO_ROOT}/scripts/eval_pusht_3d.py" \
  --stage evaluate \
  --data "${DATA_DIR}" \
  --checkpoint "${CKPT_DIR}" \
  --tokenizer "${TOKENIZER_PATH}" \
  --output "${OUTPUT_DIR}" \
  --dtype "${DTYPE}" \
  "$@"

"${PYTHON_BIN}" "${REPO_ROOT}/scripts/eval_pusht_3d.py" \
  --stage summarize \
  --data "${DATA_DIR}" \
  --output "${OUTPUT_DIR}"
