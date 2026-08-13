#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "Usage: $0 /workspace/experiment-results/usenix27/RUN_ID" >&2
  exit 2
fi

RUN_ROOT=${1%/}
RAW_ROOT="$RUN_ROOT/raw/sensitivity"
COMMAND_LOG="$RUN_ROOT/commands.log"
PROGRESS_LOG="$RUN_ROOT/metadata/benchmark-progress.log"
BUILD_DIR=${BUILD_DIR:-build-moe32}
PARAMETERS=${PARAMETERS:-parameters/bootparam_40.json}
: "${EXPECTED_GPU_UUID:?Set EXPECTED_GPU_UUID to the physical GPU UUID}"

ROUTING_SOURCE_ROOT=${ROUTING_SOURCE_ROOT:-/workspace/experiment-results/round2/routing32_fused_20260811T180920Z}
DISPATCH_COMBINE_SOURCE_ROOT=${DISPATCH_COMBINE_SOURCE_ROOT:-/workspace/experiment-results/round2/remaining32_20260812}
MAIN_SOURCE_ROOT=${MAIN_SOURCE_ROOT:-/workspace/experiment-results/round2/main32_f36a00d/gpu4_qwen}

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

if [[ ! -s "$RUN_ROOT/metadata/cheddar_commit.txt" ]]; then
  git -c safe.directory="$PWD" rev-parse HEAD \
    > "$RUN_ROOT/metadata/cheddar_commit.txt"
  git -c safe.directory="$PWD" status --short \
    > "$RUN_ROOT/metadata/cheddar_status.txt"
  sha256sum "$PARAMETERS" > "$RUN_ROOT/metadata/parameter.sha256"
  nvidia-smi -q > "$RUN_ROOT/metadata/nvidia-smi-q-before.txt"
  {
    printf 'routing_source_root=%s\n' "$ROUTING_SOURCE_ROOT"
    printf 'dispatch_combine_source_root=%s\n' \
      "$DISPATCH_COMBINE_SOURCE_ROOT"
    printf 'main_source_root=%s\n' "$MAIN_SOURCE_ROOT"
  } > "$RUN_ROOT/metadata/reuse-sources.env"
fi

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
  case "$component:$method" in
    frontend:softmax)
      grep -q '^\[Result\] PASS$' "$output" &&
        grep -q 'frontend_total_ms=' "$output"
      ;;
    routing:comparison-reuse)
      grep -q '^\[Benchmark\] measured 1/1 = ' "$output" &&
        grep -q '^\[Verification\] accuracy=.*(100.00%), false_positive=0, false_negative=0$' \
          "$output"
      ;;
    routing:ranking-independent)
      grep -q '^\[Benchmark\] ranking-independent routing seconds=' "$output" &&
        grep -q '^\[Verification\] ranking-independent support_errors=0' "$output"
      ;;
    dispatch:ccmm)
      grep -q '^\[Benchmark\] ccmm samples=' "$output" &&
        grep -q '^\[ccmm\] .* result=PASS$' "$output"
      ;;
    dispatch:naive)
      grep -q '^\[Benchmark\] naive samples=' "$output" &&
        grep -q '^\[naive\] .* result=PASS$' "$output"
      ;;
    combine:ccmm|combine:naive)
      grep -q "^\[Benchmark\] combine_${method} samples=" "$output" &&
        grep -q "^\[Correctness\] ${method}_exact .* result=PASS$" "$output" &&
        [[ $(grep -c '^\[Boundary\] .* result=PASS$' "$output" || true) -ge 2 ]]
      ;;
    expert:regular)
      grep -q '^\[Timing\] .* core_ms=' "$output" &&
        grep -q '^\[Result\] numerical_correctness=PASS' "$output"
      ;;
    *)
      return 1
      ;;
  esac
}

record_reuse() {
  local component=$1
  local method=$2
  local target_dir=$3
  local source_log=$4
  local note=$5
  local core_multiplier=${6:-1}
  local physical_batch=${7:-NA}
  local logical_batch=${8:-NA}
  local manifest="$target_dir/sample_01.reuse"

  if [[ -f "$manifest" ]]; then
    progress "SKIP_REUSE component=$component method=$method manifest=$manifest"
    return 0
  fi
  if [[ ! -f "$source_log" ]] ||
     ! validate_sample "$component" "$method" "$source_log"; then
    return 1
  fi

  mkdir -p "$target_dir"
  {
    printf 'source_log=%s\n' "$source_log"
    printf 'source_component=%s\n' "$component"
    printf 'source_method=%s\n' "$method"
    printf 'note=%s\n' "$note"
    if [[ $component == expert ]]; then
      local source_core_ms semantic_core_ms
      source_core_ms="$(
        awk '
          /^\[Timing\] / {
            for (field = 1; field <= NF; ++field) {
              if ($field ~ /^core_ms=/) {
                split($field, parts, "=")
                value = parts[2]
              }
            }
          }
          END { if (value == "") exit 1; print value }
        ' "$source_log"
      )"
      semantic_core_ms="$(
        awk -v core_ms="$source_core_ms" -v multiplier="$core_multiplier" \
          'BEGIN { printf "%.6f", core_ms * multiplier }'
      )"
      printf 'logical_batch=%s\n' "$logical_batch"
      printf 'physical_batch=%s\n' "$physical_batch"
      printf 'core_multiplier=%s\n' "$core_multiplier"
      printf 'per_evaluation_core_ms=%s\n' "$source_core_ms"
      printf 'per_semantic_expert_core_ms=%s\n' "$semantic_core_ms"
    fi
  } > "$manifest"
  progress "REUSE component=$component method=$method source=$source_log manifest=$manifest"
}

run_sample() {
  local component=$1
  local method=$2
  local target_dir=$3
  shift 3

  local output="$target_dir/sample_01.log"
  local partial="$output.partial"
  mkdir -p "$target_dir"

  if [[ -f "$output" ]]; then
    progress "SKIP component=$component method=$method output=$output"
    return
  fi
  if [[ -e "$partial" ]]; then
    local interrupted="${output%.log}.interrupted_$(date -u +%Y%m%dT%H%M%SZ)"
    mv "$partial" "$interrupted"
    progress "RETRY component=$component method=$method archived=$interrupted"
  fi
  if compgen -G "${output%.log}.failed_*" > /dev/null; then
    progress "SKIP_FAILED component=$component method=$method output=$output"
    return
  fi

  printf '[%s] component=%q method=%q output=%q command=' \
    "$(timestamp)" "$component" "$method" "$output" >> "$COMMAND_LOG"
  printf '%q ' "$@" >> "$COMMAND_LOG"
  printf '\n' >> "$COMMAND_LOG"
  progress "START component=$component method=$method output=$output"

  local status=0
  "$@" > "$partial" 2>&1 || status=$?
  if [[ $status -ne 0 ]]; then
    local failed_log="${output%.log}.failed_exit${status}"
    if grep -q 'out_of_memory\|cudaErrorMemoryAllocation' "$partial"; then
      failed_log="${output%.log}.failed_oom"
    fi
    mv "$partial" "$failed_log"
    printf '[%s] status=%d log=%s\n' "$(timestamp)" "$status" \
      "$failed_log" >> "$COMMAND_LOG"
    progress "FAIL_CONTINUE component=$component method=$method exit=$status log=$failed_log"
    return
  fi
  if ! validate_sample "$component" "$method" "$partial"; then
    local failed_log="${output%.log}.failed_validation"
    mv "$partial" "$failed_log"
    printf '[%s] status=validation-failed log=%s\n' "$(timestamp)" \
      "$failed_log" >> "$COMMAND_LOG"
    progress "FAIL_CONTINUE component=$component method=$method validation log=$failed_log"
    return
  fi

  mv "$partial" "$output"
  printf '[%s] status=0 log=%s\n' "$(timestamp)" "$output" \
    >> "$COMMAND_LOG"
  progress "DONE component=$component method=$method output=$output"
}

run_frontend() {
  local experts=$1
  local target="$RAW_ROOT/frontend/E${experts}/softmax"
  run_sample frontend softmax "$target" \
    "$BUILD_DIR/example/moe/test_softmax" \
    --parameters "$PARAMETERS" --skip-routing --input-dim 2048 \
    --num-experts "$experts" --sequence-length 128 --top-k 4 \
    --capacity-factor 2
}

run_routing() {
  local experts=$1 top_k=$2 method=$3
  local target="$RAW_ROOT/routing/E${experts}_K${top_k}/$method"
  if [[ $method == comparison-reuse ]]; then
    run_sample routing "$method" "$target" \
      "$BUILD_DIR/example/moe/test_routing" \
      --parameters "$PARAMETERS" --sequence-length 128 \
      --num-experts "$experts" --top-k "$top_k" --capacity-factor 2 \
      --warmup-runs 1 --runs 1 --separated-scores
  else
    run_sample routing "$method" "$target" \
      "$BUILD_DIR/example/moe/test_routing_ranking_independent" \
      --parameter "$PARAMETERS" --sequence-length 128 \
      --num-experts "$experts" --top-k "$top_k" --capacity-factor 2 \
      --separated-scores
  fi
}

run_sparse() {
  local experts=$1 top_k=$2 component=$3 method=$4
  local target="$RAW_ROOT/$component/E${experts}_K${top_k}/$method"
  run_sample "$component" "$method" "$target" \
    "$BUILD_DIR/example/moe/test_$component" --method "$method" \
    --parameters "$PARAMETERS" --sequence-length 128 \
    --num-experts "$experts" --top-k "$top_k" --capacity-factor 2 \
    --hidden-size 2048 --warmup 1 --runs 1
}

run_expert_with_multiplier() {
  local logical_batch=$1
  local physical_batch=$2
  local core_multiplier=$3
  shift 3

  "$@" | awk -v logical_batch="$logical_batch" \
    -v physical_batch="$physical_batch" \
    -v core_multiplier="$core_multiplier" '
      { print }
      /^\[Timing\] / {
        for (field = 1; field <= NF; ++field) {
          if ($field ~ /^core_ms=/) {
            split($field, parts, "=")
            core_ms = parts[2]
          }
        }
      }
      /^\[Result\] numerical_correctness=PASS/ { correctness_pass = 1 }
      END {
        if (core_ms == "" || !correctness_pass) {
          print "Expert aggregate could not find a valid core timing" \
            > "/dev/stderr"
          exit 3
        }
        printf("[ExpertAggregate] logical_batch=%d physical_batch=%d " \
               "core_multiplier=%d per_evaluation_core_ms=%.6f " \
               "per_semantic_expert_core_ms=%.6f result=PASS\n",
               logical_batch, physical_batch, core_multiplier, core_ms,
               core_ms * core_multiplier)
      }
    '
}

run_expert() {
  local logical_batch=$1
  local physical_batch=$logical_batch
  if (( physical_batch > 16 )); then
    physical_batch=16
  fi
  local core_multiplier=$((
    (logical_batch + physical_batch - 1) / physical_batch
  ))
  local target="$RAW_ROOT/expert/B${logical_batch}/regular"
  run_sample expert regular "$target" \
    run_expert_with_multiplier "$logical_batch" "$physical_batch" \
    "$core_multiplier" \
    "$BUILD_DIR/example/moe/test_expert" --parameters "$PARAMETERS" \
    --activation swiglu --input-dim 2048 --hidden-dim 1408 \
    --output-dim 2048 --batch-size "$physical_batch"
}

progress "FORMAL SENSITIVITY BENCHMARK BEGIN gpu_uuid=$EXPECTED_GPU_UUID build_dir=$BUILD_DIR parameters=$PARAMETERS samples=1 methods=comparison-reuse+ccmm,ranking-independent+naive"

# Gate+Softmax depends on E, G, and D but not K. Reuse exact E=8,16,64
# frontend logs from the routing microbenchmark.
for experts in 8 16 32 64 128; do
  source_log="$ROUTING_SOURCE_ROOT/raw/micro/routing/softmax/E${experts}_Kshared_G128/sample_01.log"
  target="$RAW_ROOT/frontend/E${experts}/softmax"
  if ! record_reuse frontend softmax "$target" "$source_log" \
      "exact E=$experts,G=128,D=2048 frontend; independent of K"; then
    run_frontend "$experts"
  fi
done

# Nine unique shapes cover both sweeps. E=64,K=4 is shared by both panels.
POINTS=(
  '8 4' '16 4' '32 4' '64 4' '128 4'
  '64 2' '64 8' '64 16' '64 32'
)

for point in "${POINTS[@]}"; do
  read -r experts top_k <<< "$point"
  for method in comparison-reuse ranking-independent; do
    source_k=$top_k
    note="exact E=$experts,K=$top_k,G=128 routing"
    if [[ $experts -eq 64 && $top_k -eq 8 ]]; then
      source_k=6
      note="source directory is K6, but the recorded command and log execute physical K=8"
    fi
    source_log="$ROUTING_SOURCE_ROOT/raw/micro/routing/$method/E${experts}_K${source_k}_G128/sample_01.log"
    target="$RAW_ROOT/routing/E${experts}_K${top_k}/$method"
    if ! record_reuse routing "$method" "$target" "$source_log" "$note"; then
      run_routing "$experts" "$top_k" "$method"
    fi
  done

  for component in dispatch combine; do
    for method in ccmm naive; do
      source_k=$top_k
      note="exact E=$experts,K=$top_k,G=128,D=2048 sparse-execution point"
      if [[ $experts -eq 64 && $top_k -eq 8 ]]; then
        source_k=6
        note="source command uses semantic K=6, with the same physical K_layout=8,U_layout=32 execution shape"
      fi
      source_log="$DISPATCH_COMBINE_SOURCE_ROOT/raw/micro/dispatch_combine/$component/$method/K${source_k}_G128/sample_01.log"
      target="$RAW_ROOT/$component/E${experts}_K${top_k}/$method"
      if [[ $experts -eq 64 && ($top_k -eq 4 || $top_k -eq 8) ]] &&
         record_reuse "$component" "$method" "$target" "$source_log" \
           "$note"; then
        continue
      fi
      run_sparse "$experts" "$top_k" "$component" "$method"
    done
  done
done

# Rank-blocked Expert execution uses B=16 blocks. Logical B=32/64/128 cells
# therefore reuse one measured B=16 core with multipliers 2/4/8.
for batch_size in 8 16 32 64 128; do
  source_log=
  note=
  physical_batch=$batch_size
  if (( physical_batch > 16 )); then
    physical_batch=16
  fi
  core_multiplier=$((
    (batch_size + physical_batch - 1) / physical_batch
  ))
  if (( batch_size >= 16 )); then
    source_log="$MAIN_SOURCE_ROOT/raw/main/qwen/expert/regular/sample_01.log"
    if [[ ! -f $source_log ]]; then
      source_log="$RAW_ROOT/expert/B16/regular/sample_01.log"
    fi
    note="rank-blocked SwiGLU D=2048,H=1408 logical B=$batch_size uses B=$physical_batch core x$core_multiplier"
  fi
  target="$RAW_ROOT/expert/B${batch_size}/regular"
  if [[ -n $source_log ]] &&
     record_reuse expert regular "$target" "$source_log" "$note" \
       "$core_multiplier" "$physical_batch" "$batch_size"; then
    continue
  fi
  run_expert "$batch_size"
done

progress "FORMAL SENSITIVITY BENCHMARK COMPLETE"
