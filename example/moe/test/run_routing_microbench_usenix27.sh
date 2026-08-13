#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "Usage: $0 /workspace/experiment-results/usenix27/RUN_ID" >&2
  exit 2
fi

RUN_ROOT=${1%/}
RAW_ROOT="$RUN_ROOT/raw/micro/routing"
COMMAND_LOG="$RUN_ROOT/commands.log"
PROGRESS_LOG="$RUN_ROOT/metadata/benchmark-progress.log"
BUILD_DIR=${BUILD_DIR:-build-moe32}
PARAMETERS=${PARAMETERS:-parameters/bootparam_40.json}
SAMPLES=(01)
: "${EXPECTED_GPU_UUID:?Set EXPECTED_GPU_UUID to the physical GPU UUID}"

mapfile -t visible_gpu_uuids < <(
  nvidia-smi --query-gpu=uuid --format=csv,noheader,nounits
)
if [[ ${#visible_gpu_uuids[@]} -ne 1 ||
      ${visible_gpu_uuids[0]} != "$EXPECTED_GPU_UUID" ]]; then
  printf 'Expected only GPU %s, but container sees: %s\n' \
    "$EXPECTED_GPU_UUID" "${visible_gpu_uuids[*]:-none}" >&2
  exit 1
fi
read -r initial_memory_mib initial_utilization <<< "$(
  nvidia-smi --query-gpu=memory.used,utilization.gpu \
    --format=csv,noheader,nounits | tr -d ','
)"
if (( initial_memory_mib > 100 || initial_utilization > 5 )); then
  printf 'GPU %s is not idle: memory.used=%s MiB, utilization=%s%%\n' \
    "$EXPECTED_GPU_UUID" "$initial_memory_mib" "$initial_utilization" >&2
  exit 1
fi

mkdir -p "$RAW_ROOT" "$RUN_ROOT/metadata" "$RUN_ROOT/summary" \
  "$RUN_ROOT/derived"

timestamp() {
  date -u +%Y-%m-%dT%H:%M:%SZ
}

progress() {
  printf '[%s] %s\n' "$(timestamp)" "$*" | tee -a "$PROGRESS_LOG"
}

validate_sample() {
  local method=$1
  local output=$2
  case "$method" in
    softmax)
      grep -q '^\[Result\] PASS$' "$output" &&
        grep -q 'frontend_total_ms=' "$output"
      ;;
    comparison-reuse)
      [[ $(grep -c '^\[Benchmark\] measured 1/1 = ' "$output" || true) -eq 1 ]] &&
        grep -q '^\[Verification\] accuracy=' "$output"
      ;;
    bitonic)
      grep -q '^\[Benchmark\] bitonic routing seconds=' "$output" &&
        grep -q '^\[Verification\] bitonic topk_errors=' "$output"
      ;;
    ranking-independent)
      grep -q '^\[Benchmark\] ranking-independent routing seconds=' "$output" &&
        grep -q '^\[Verification\] ranking-independent support_errors=' "$output"
      ;;
    *)
      return 1
      ;;
  esac
}

run_sample() {
  local method=$1
  local experts=$2
  local top_k=$3
  local group_size=$4
  local sample_id=$5
  shift 5

  local output_dir="$RAW_ROOT/$method/E${experts}_K${top_k}_G${group_size}"
  local output="$output_dir/sample_${sample_id}.log"
  local partial="$output.partial"
  local point_skip="$output_dir/POINT_SKIPPED"
  mkdir -p "$output_dir"
  if [[ -f "$point_skip" ]]; then
    progress "SKIP_POINT method=$method E=$experts K=$top_k G=$group_size sample=$sample_id reason=$(<"$point_skip")"
    return
  fi
  if [[ -f "$output" ]]; then
    progress "SKIP method=$method E=$experts K=$top_k G=$group_size sample=$sample_id"
    return
  fi
  if compgen -G "${output%.log}.failed_*" > /dev/null; then
    progress "SKIP_FAILED method=$method E=$experts K=$top_k G=$group_size sample=$sample_id"
    return
  fi
  if [[ -e "$partial" ]]; then
    if grep -q 'out_of_memory\|cudaErrorMemoryAllocation' "$partial"; then
      mv "$partial" "${output%.log}.failed_oom"
      printf '%s\n' 'UNSUPPORTED(runtime OOM on A800-SXM4-80GB)' > "$point_skip"
      progress "SKIP_POINT method=$method E=$experts K=$top_k G=$group_size sample=$sample_id reason=OOM"
    else
      mv "$partial" "${output%.log}.failed_interrupted"
      progress "SKIP_FAILED method=$method E=$experts K=$top_k G=$group_size sample=$sample_id reason=stale-partial"
    fi
    return
  fi

  printf '[%s] method=%q E=%q K=%q G=%q sample=%q command=' \
    "$(timestamp)" "$method" "$experts" "$top_k" "$group_size" \
    "$sample_id" >> "$COMMAND_LOG"
  printf '%q ' "$@" >> "$COMMAND_LOG"
  printf '\n' >> "$COMMAND_LOG"
  progress "START method=$method E=$experts K=$top_k G=$group_size sample=$sample_id"

  local status=0
  "$@" > "$partial" 2>&1 || status=$?
  if [[ $status -ne 0 ]]; then
    local failed_log="${output%.log}.failed_exit${status}"
    if grep -q 'out_of_memory\|cudaErrorMemoryAllocation' "$partial"; then
      failed_log="${output%.log}.failed_oom"
      printf '%s\n' 'UNSUPPORTED(runtime OOM on A800-SXM4-80GB)' > "$point_skip"
    fi
    mv "$partial" "$failed_log"
    printf '[%s] status=%d log=%s\n' "$(timestamp)" "$status" "$failed_log" \
      >> "$COMMAND_LOG"
    progress "FAIL_CONTINUE method=$method E=$experts K=$top_k G=$group_size sample=$sample_id exit=$status log=$failed_log"
    return
  fi
  if ! validate_sample "$method" "$partial"; then
    local failed_log="${output%.log}.failed_validation"
    mv "$partial" "$failed_log"
    printf '[%s] status=validation-failed log=%s\n' \
      "$(timestamp)" "$failed_log" >> "$COMMAND_LOG"
    progress "FAIL_CONTINUE method=$method E=$experts K=$top_k G=$group_size sample=$sample_id validation log=$failed_log"
    return
  fi

  mv "$partial" "$output"
  printf '[%s] status=0 log=%s\n' "$(timestamp)" "$output" >> "$COMMAND_LOG"
  progress "DONE method=$method E=$experts K=$top_k G=$group_size sample=$sample_id"
}

progress "FORMAL ROUTING BENCHMARK BEGIN gpu_uuid=$EXPECTED_GPU_UUID build_dir=$BUILD_DIR parameters=$PARAMETERS samples=${#SAMPLES[@]} rmm_initial_pool_fraction=0.90"

# Gate+Softmax depends on E and G, not K. E=64 samples are shared by K=4/6.
for experts in 64 8 16; do
  for group_size in 32 64 128 256; do
    for sample in "${SAMPLES[@]}"; do
      run_sample softmax "$experts" shared "$group_size" "$sample" \
        "$BUILD_DIR/example/moe/test_softmax" \
        --parameters "$PARAMETERS" --skip-routing --input-dim 2048 \
        --num-experts "$experts" --sequence-length "$group_size" \
        --top-k 2 --capacity-factor 2
    done
  done
done

for case_spec in '64 4' '64 6' '8 2' '16 2'; do
  read -r experts top_k <<< "$case_spec"
  routing_top_k=$top_k
  if [[ $top_k -eq 6 ]]; then
    routing_top_k=8
  fi
  for group_size in 32 64 128 256; do
    for sample in "${SAMPLES[@]}"; do
      run_sample comparison-reuse "$experts" "$top_k" "$group_size" "$sample" \
        "$BUILD_DIR/example/moe/test_routing" \
        --parameters "$PARAMETERS" --sequence-length "$group_size" \
        --num-experts "$experts" --top-k "$routing_top_k" --capacity-factor 2 \
        --warmup-runs 1 --runs 1 --separated-scores
    done
  done
done

for case_spec in '64 4' '64 6' '8 2' '16 2'; do
  read -r experts top_k <<< "$case_spec"
  for group_size in 32 64 128 256; do
    for sample in "${SAMPLES[@]}"; do
      run_sample bitonic "$experts" "$top_k" "$group_size" "$sample" \
        "$BUILD_DIR/example/moe/test_routing_bitonic" \
        --parameter "$PARAMETERS" --sequence-length "$group_size" \
        --num-experts "$experts" --top-k "$top_k" --capacity-factor 2 \
        --separated-scores
    done
  done
done

for case_spec in '64 4' '64 6' '8 2' '16 2'; do
  read -r experts top_k <<< "$case_spec"
  routing_top_k=$top_k
  if [[ $top_k -eq 6 ]]; then
    routing_top_k=8
  fi
  for group_size in 32 64 128; do
    for sample in "${SAMPLES[@]}"; do
      run_sample ranking-independent "$experts" "$top_k" "$group_size" "$sample" \
        "$BUILD_DIR/example/moe/test_routing_ranking_independent" \
        --parameter "$PARAMETERS" --sequence-length "$group_size" \
        --num-experts "$experts" --top-k "$routing_top_k" --capacity-factor 2 \
        --separated-scores
    done
  done
done

progress "FORMAL ROUTING BENCHMARK COMPLETE"
