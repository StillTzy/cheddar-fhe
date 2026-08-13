#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "Usage: $0 /workspace/experiment-results/usenix27/RUN_ID" >&2
  exit 2
fi

RUN_ROOT=${1%/}
RAW_ROOT="$RUN_ROOT/raw/micro/dispatch_combine"
COMMAND_LOG="$RUN_ROOT/commands.log"
PROGRESS_LOG="$RUN_ROOT/metadata/benchmark-progress.log"
BUILD_DIR=${BUILD_DIR:-build-moe32}
PARAMETERS=${PARAMETERS:-parameters/bootparam_40.json}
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

mkdir -p "$RAW_ROOT" "$RUN_ROOT/metadata" "$RUN_ROOT/summary"

timestamp() {
  date -u +%Y-%m-%dT%H:%M:%SZ
}

progress() {
  printf '[%s] %s\n' "$(timestamp)" "$*" | tee -a "$PROGRESS_LOG"
}

validate_sample() {
  local component=$1
  local method=$2
  local output=$3
  if [[ $component == dispatch ]]; then
    case "$method" in
      ccmm)
        grep -q '^\[Benchmark\] ccmm samples=' "$output" &&
          grep -q '^\[ccmm\] .* result=PASS$' "$output"
        ;;
      rotacc)
        grep -q '^\[Benchmark\] rotacc_core_compact samples=' "$output" &&
          grep -q '^\[rotacc_raw\] .* result=PASS$' "$output" &&
          grep -q '^\[rotacc_compact\] .* result=PASS$' "$output"
        ;;
      naive)
        grep -q '^\[Benchmark\] naive samples=' "$output" &&
          grep -q '^\[naive\] .* result=PASS$' "$output"
        ;;
      *)
        return 1
        ;;
    esac
  else
    grep -q "^\[Benchmark\] combine_${method} samples=" "$output" &&
      grep -q "^\[Correctness\] ${method}_exact .* result=PASS$" "$output" &&
      [[ $(grep -c '^\[Boundary\] .* result=PASS$' "$output" || true) -ge 2 ]]
  fi
}

run_sample() {
  local component=$1
  local method=$2
  local top_k=$3
  local group_size=$4
  local sample_id=$5
  shift 5

  local output_dir="$RAW_ROOT/$component/$method/K${top_k}_G${group_size}"
  local output="$output_dir/sample_${sample_id}.log"
  local partial="$output.partial"
  local point_skip="$output_dir/POINT_SKIPPED"
  mkdir -p "$output_dir"

  if [[ -f "$point_skip" ]]; then
    progress "SKIP_POINT component=$component method=$method K=$top_k G=$group_size sample=$sample_id reason=$(<"$point_skip")"
    return
  fi
  if [[ -f "$output" ]]; then
    progress "SKIP component=$component method=$method K=$top_k G=$group_size sample=$sample_id"
    return
  fi
  if compgen -G "${output%.log}.failed_*" > /dev/null; then
    progress "SKIP_FAILED component=$component method=$method K=$top_k G=$group_size sample=$sample_id"
    return
  fi
  if [[ -e "$partial" ]]; then
    if grep -q 'out_of_memory\|cudaErrorMemoryAllocation' "$partial"; then
      mv "$partial" "${output%.log}.failed_oom"
      printf '%s\n' 'UNSUPPORTED(runtime OOM on A800-SXM4-80GB)' > "$point_skip"
      progress "SKIP_POINT component=$component method=$method K=$top_k G=$group_size sample=$sample_id reason=OOM"
    else
      local history_dir="$output_dir/attempt-history"
      local interrupted
      mkdir -p "$history_dir"
      interrupted="$history_dir/sample_${sample_id}.log.interrupted_$(date -u +%Y%m%dT%H%M%SZ)"
      mv "$partial" "$interrupted"
      progress "RETRY component=$component method=$method K=$top_k G=$group_size sample=$sample_id archived=$interrupted"
      run_sample "$component" "$method" "$top_k" "$group_size" \
        "$sample_id" "$@"
    fi
    return
  fi

  printf '[%s] component=%q method=%q K=%q G=%q sample=%q command=' \
    "$(timestamp)" "$component" "$method" "$top_k" "$group_size" \
    "$sample_id" >> "$COMMAND_LOG"
  printf '%q ' "$@" >> "$COMMAND_LOG"
  printf '\n' >> "$COMMAND_LOG"
  progress "START component=$component method=$method K=$top_k G=$group_size sample=$sample_id"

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
    progress "FAIL_CONTINUE component=$component method=$method K=$top_k G=$group_size sample=$sample_id exit=$status log=$failed_log"
    return
  fi
  if ! validate_sample "$component" "$method" "$partial"; then
    local failed_log="${output%.log}.failed_validation"
    mv "$partial" "$failed_log"
    printf '[%s] status=validation-failed log=%s\n' \
      "$(timestamp)" "$failed_log" >> "$COMMAND_LOG"
    progress "FAIL_CONTINUE component=$component method=$method K=$top_k G=$group_size sample=$sample_id validation log=$failed_log"
    return
  fi

  mv "$partial" "$output"
  printf '[%s] status=0 log=%s\n' "$(timestamp)" "$output" >> "$COMMAND_LOG"
  progress "DONE component=$component method=$method K=$top_k G=$group_size sample=$sample_id"
}

E=64
D=2048
ALPHA=2
SAMPLES=(01)

progress "FORMAL DISPATCH_COMBINE BENCHMARK BEGIN gpu_uuid=$EXPECTED_GPU_UUID E=$E D=$D alpha=$ALPHA build_dir=$BUILD_DIR parameters=$PARAMETERS methods=ccmm,rotacc,naive samples=${#SAMPLES[@]}"

for component in dispatch combine; do
  for method in ccmm rotacc naive; do
    for top_k in 4 6; do
      for group_size in 32 64 128 256; do
        for sample in "${SAMPLES[@]}"; do
          if [[ $component == dispatch ]]; then
            run_sample "$component" "$method" "$top_k" "$group_size" "$sample" \
              "$BUILD_DIR/example/moe/test_dispatch" --method "$method" \
              --parameters "$PARAMETERS" --sequence-length "$group_size" \
              --num-experts "$E" --top-k "$top_k" \
              --capacity-factor "$ALPHA" --hidden-size "$D" \
              --warmup 1 --runs 1
          else
            run_sample "$component" "$method" "$top_k" "$group_size" "$sample" \
              "$BUILD_DIR/example/moe/test_combine" --method "$method" \
              --parameters "$PARAMETERS" --sequence-length "$group_size" \
              --num-experts "$E" --top-k "$top_k" \
              --capacity-factor "$ALPHA" --hidden-size "$D" \
              --warmup 1 --runs 1
          fi
        done
      done
    done
  done
done

progress "FORMAL DISPATCH_COMBINE BENCHMARK COMPLETE"
