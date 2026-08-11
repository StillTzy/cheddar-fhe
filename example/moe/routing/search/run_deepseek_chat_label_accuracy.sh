#!/usr/bin/env bash

set -euo pipefail

IMAGE="${IMAGE:-verlai/verl:app-verl0.6-transformers4.56.1-sglang0.5.2-mcore0.13.0-te2.2}"
GPU_INDEX="${GPU_INDEX:-6}"
DRY_RUN="${DRY_RUN:-0}"

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(git -C "$SCRIPT_DIR" rev-parse --show-toplevel)"
WORKSPACE_ROOT="$(dirname "$REPO_ROOT")"
CONTAINER_REPO="/workspace/$(basename "$REPO_ROOT")"

EVALUATOR="example/moe/routing/search/evaluate_qwen_balanced_accuracy.py"
MANIFEST="example/moe/routing/search/benchmark_manifests/qwen_paper_full_benchmark.jsonl"
CATALOG="artifacts/cmp_precision_search/qwen_real/cmp_candidate_catalog_real.csv"
ALLOCATION="artifacts/cmp_precision_search/qwen_real/model_allocations/baseline_current.json"
MODEL_HOST="$WORKSPACE_ROOT/models/deepseek-moe-16b-chat-ms"
MODEL_CONTAINER="/workspace/models/deepseek-moe-16b-chat-ms"
MODEL_REVISION="eefd8ac7e8dc90e095129fe1a537d5e236b2e57c"
OUTPUT_ROOT="artifacts/cmp_precision_search/deepseek_chat_full_benchmark_label"
EXPECTED_SAMPLES=4777

for required in "$EVALUATOR" "$MANIFEST" "$CATALOG" "$ALLOCATION"; do
  if [[ ! -s "$REPO_ROOT/$required" ]]; then
    echo "required file is missing or empty: $REPO_ROOT/$required" >&2
    exit 1
  fi
done
if [[ "$(wc -l < "$REPO_ROOT/$MANIFEST")" -ne "$EXPECTED_SAMPLES" ]]; then
  echo "benchmark manifest does not contain $EXPECTED_SAMPLES records" >&2
  exit 1
fi
if [[ ! -s "$MODEL_HOST/config.json" ]]; then
  echo "DeepSeek chat model is missing at $MODEL_HOST" >&2
  exit 1
fi
if [[ "$(find "$MODEL_HOST" -maxdepth 1 -name 'model-*.safetensors' | wc -l)" -ne 7 ]]; then
  echo "DeepSeek chat model does not have all seven weight shards" >&2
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
  local output_dir="$2"
  local group_size="$3"
  local capacity="$4"
  local batch_size="$5"
  local expected_predictions="$6"
  shift 6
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
    --model "$MODEL_CONTAINER"
    --model-family deepseek_chat
    --revision "$MODEL_REVISION"
    --manifest "$MANIFEST"
    --catalog "$CATALOG"
    --allocation "$ALLOCATION"
    --output-dir "$output_dir"
    --split benchmark
    --scoring label
    --use-chat-template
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

run_eval \
  "DeepSeek chat native label baseline" \
  "$OUTPUT_ROOT/native" 128 24 32 "$EXPECTED_SAMPLES" native

for group_size in 64 128 256 512; do
  capacity=$((group_size * 12 / 64))
  if [[ "$group_size" -eq 512 ]]; then
    batch_size=2
  else
    batch_size=4
  fi
  run_eval \
    "DeepSeek chat G=$group_size U=$capacity exact+Chebyshev" \
    "$OUTPUT_ROOT/g$group_size" \
    "$group_size" "$capacity" "$batch_size" \
    "$((EXPECTED_SAMPLES * 2))" exact polynomial
done

if [[ "$DRY_RUN" == "1" ]]; then
  echo "Dry run complete; no evaluations were started."
else
  echo "All DeepSeek chat label-accuracy runs are complete."
fi
