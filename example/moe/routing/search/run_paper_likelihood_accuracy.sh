#!/usr/bin/env bash

set -euo pipefail

IMAGE="${IMAGE:-verlai/verl:app-verl0.6-transformers4.56.1-sglang0.5.2-mcore0.13.0-te2.2}"
GPU_INDEX="${GPU_INDEX:-6}"
DRY_RUN="${DRY_RUN:-0}"
TARGET="${1:-all}"

case "$TARGET" in
  all | qwen | deepseek) ;;
  *)
    echo "usage: $0 [all|qwen|deepseek]" >&2
    exit 2
    ;;
esac

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(git -C "$SCRIPT_DIR" rev-parse --show-toplevel)"
WORKSPACE_ROOT="$(dirname "$REPO_ROOT")"
CONTAINER_REPO="/workspace/$(basename "$REPO_ROOT")"

EVALUATOR="example/moe/routing/search/evaluate_qwen_balanced_accuracy.py"
MANIFEST="example/moe/routing/search/benchmark_manifests/paper_full_benchmark_with_choices.jsonl"
CATALOG="artifacts/cmp_precision_search/qwen_real/cmp_candidate_catalog_real.csv"
ALLOCATION="artifacts/cmp_precision_search/qwen_real/model_allocations/baseline_current.json"

QWEN_MODEL="/workspace/models/Qwen1.5-MoE-A2.7B"
QWEN_REVISION="1a758c50ecb6350748b9ce0a99d2352fd9fc11c9"
QWEN_OUTPUT="artifacts/cmp_precision_search/qwen_full_benchmark_likelihood"

DEEPSEEK_MODEL="/workspace/models/deepseek-moe-16b-base-ms"
DEEPSEEK_REVISION="521d2bc4fb69a3f3ae565310fcc3b65f97af2580"
DEEPSEEK_OUTPUT="artifacts/cmp_precision_search/deepseek_full_benchmark"

EXPECTED_SAMPLES=4777

require_file() {
  if [[ ! -s "$REPO_ROOT/$1" ]]; then
    echo "required file is missing or empty: $REPO_ROOT/$1" >&2
    exit 1
  fi
}

require_file "$EVALUATOR"
require_file "$MANIFEST"
require_file "$CATALOG"
require_file "$ALLOCATION"
if [[ ! -s "$WORKSPACE_ROOT/models/Qwen1.5-MoE-A2.7B/config.json" ]]; then
  echo "Qwen model is missing under $WORKSPACE_ROOT/models" >&2
  exit 1
fi
if [[ ! -s "$WORKSPACE_ROOT/models/deepseek-moe-16b-base-ms/config.json" ]]; then
  echo "DeepSeek model is missing under $WORKSPACE_ROOT/models" >&2
  exit 1
fi

manifest_count="$(wc -l < "$REPO_ROOT/$MANIFEST")"
if [[ "$manifest_count" -ne "$EXPECTED_SAMPLES" ]]; then
  echo "manifest has $manifest_count records; expected $EXPECTED_SAMPLES" >&2
  exit 1
fi
if ! jq -e 'has("choice_contexts") and has("choice_continuations")' \
  "$REPO_ROOT/$MANIFEST" >/dev/null; then
  echo "manifest lacks likelihood-scoring fields" >&2
  exit 1
fi

if [[ "$DRY_RUN" != "1" ]]; then
  gpu_memory="$(nvidia-smi -i "$GPU_INDEX" --query-gpu=memory.used \
    --format=csv,noheader,nounits | tr -d ' ')"
  if [[ "$gpu_memory" -ge 1024 ]]; then
    echo "GPU $GPU_INDEX is not empty: ${gpu_memory} MiB is in use" >&2
    exit 1
  fi
fi

is_complete() {
  local output_dir="$1"
  local expected_predictions="$2"
  local host_output="$REPO_ROOT/$output_dir"

  [[ -s "$host_output/model_accuracy.csv" ]] || return 1
  [[ -s "$host_output/model_accuracy_metadata.json" ]] || return 1
  [[ -s "$host_output/predictions.jsonl" ]] || return 1
  [[ "$(wc -l < "$host_output/predictions.jsonl")" -eq "$expected_predictions" ]]
}

run_eval() {
  local label="$1"
  local family="$2"
  local model="$3"
  local revision="$4"
  local output_dir="$5"
  local group_size="$6"
  local capacity="$7"
  local batch_size="$8"
  local expected_predictions="$9"
  shift 9
  local modes=("$@")

  if is_complete "$output_dir" "$expected_predictions"; then
    echo "[skip] $label: complete result already exists at $output_dir"
    return
  fi

  local command=(
    docker run --rm
    --gpus "device=$GPU_INDEX"
    --ipc=host
    -e HF_HUB_OFFLINE=1
    -e TRANSFORMERS_OFFLINE=1
    -e TOKENIZERS_PARALLELISM=false
    -v "$WORKSPACE_ROOT:/workspace"
    -w "$CONTAINER_REPO"
    "$IMAGE"
    python -u "$EVALUATOR"
    --model "$model"
    --model-family "$family"
    --revision "$revision"
    --manifest "$MANIFEST"
    --catalog "$CATALOG"
    --allocation "$ALLOCATION"
    --output-dir "$output_dir"
    --split benchmark
    --scoring choice_loglikelihood
    --group-size "$group_size"
    --padded-experts 64
    --capacity "$capacity"
    --batch-size "$batch_size"
    --progress-every 100
    --device cuda:0
  )
  local mode
  for mode in "${modes[@]}"; do
    command+=(--mode "$mode")
  done

  printf '[run] %s\n' "$label"
  printf ' %q' "${command[@]}"
  printf '\n'
  if [[ "$DRY_RUN" == "1" ]]; then
    return
  fi

  "${command[@]}"
  if ! is_complete "$output_dir" "$expected_predictions"; then
    echo "$label finished without a complete result" >&2
    exit 1
  fi
}

run_model() {
  local family="$1"
  local model="$2"
  local revision="$3"
  local output_root="$4"
  local top_k="$5"

  local native_capacity=$((128 * 2 * top_k / 64))
  run_eval \
    "$family native likelihood baseline" \
    "$family" "$model" "$revision" "$output_root/native_choice_loglikelihood" \
    128 "$native_capacity" 16 "$EXPECTED_SAMPLES" native

  local group_size
  local batch_size
  for group_size in 64 128 256 512; do
    case "$group_size" in
      64 | 128) batch_size=4 ;;
      256) batch_size=2 ;;
      512) batch_size=1 ;;
    esac
    local capacity=$((group_size * 2 * top_k / 64))
    run_eval \
      "$family G=$group_size U=$capacity exact+Chebyshev" \
      "$family" "$model" "$revision" \
      "$output_root/g${group_size}_choice_loglikelihood" \
      "$group_size" "$capacity" "$batch_size" \
      "$((EXPECTED_SAMPLES * 2))" exact polynomial
  done
}

if [[ "$TARGET" == "all" || "$TARGET" == "qwen" ]]; then
  run_model qwen "$QWEN_MODEL" "$QWEN_REVISION" "$QWEN_OUTPUT" 4
fi
if [[ "$TARGET" == "all" || "$TARGET" == "deepseek" ]]; then
  run_model deepseek "$DEEPSEEK_MODEL" "$DEEPSEEK_REVISION" "$DEEPSEEK_OUTPUT" 6
fi

if [[ "$DRY_RUN" == "1" ]]; then
  echo "Dry run complete; no evaluations were started."
else
  echo "All requested likelihood accuracy runs are complete."
fi
