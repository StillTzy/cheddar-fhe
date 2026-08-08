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
PARAMETERS=parameters/bootparam_40_64bit.json
: "${EXPECTED_GPU_UUID:?Set EXPECTED_GPU_UUID to the physical GPU UUID}"

ROUTING_SOURCE_ROOT=${ROUTING_SOURCE_ROOT:-/workspace/experiment-results/usenix27/20260806T123816Z_c7b2638dfce8_routing}
DISPATCH_COMBINE_SOURCE_ROOT=${DISPATCH_COMBINE_SOURCE_ROOT:-/workspace/experiment-results/usenix27/20260807T091929Z_dispatch_combine_c7b2638dfce8}
MAIN_SOURCE_ROOT=${MAIN_SOURCE_ROOT:-/workspace/experiment-results/usenix27/20260808T_main_dc1847a8d7c2}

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

if [[ ! -f "$RUN_ROOT/metadata/cheddar_commit.txt" ]]; then
  git rev-parse HEAD > "$RUN_ROOT/metadata/cheddar_commit.txt"
  git status --short > "$RUN_ROOT/metadata/cheddar_status.txt"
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
        grep -q '^\[Verification\] accuracy=' "$output"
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
    ./build/example/moe/test_softmax \
    --parameters "$PARAMETERS" --skip-routing --input-dim 2048 \
    --num-experts "$experts" --sequence-length 128 --top-k 4 \
    --capacity-factor 2
}

run_routing() {
  local experts=$1 top_k=$2 method=$3
  local target="$RAW_ROOT/routing/E${experts}_K${top_k}/$method"
  if [[ $method == comparison-reuse ]]; then
    run_sample routing "$method" "$target" \
      ./build/example/moe/test_routing \
      --parameters "$PARAMETERS" --sequence-length 128 \
      --num-experts "$experts" --top-k "$top_k" --capacity-factor 2 \
      --warmup-runs 1 --runs 1 --separated-scores
  else
    run_sample routing "$method" "$target" \
      ./build/example/moe/test_routing_ranking_independent \
      --parameter "$PARAMETERS" --sequence-length 128 \
      --num-experts "$experts" --top-k "$top_k" --capacity-factor 2 \
      --separated-scores
  fi
}

run_sparse() {
  local experts=$1 top_k=$2 component=$3 method=$4
  local target="$RAW_ROOT/$component/E${experts}_K${top_k}/$method"
  run_sample "$component" "$method" "$target" \
    ./build/example/moe/test_"$component" --method "$method" \
    --parameters "$PARAMETERS" --sequence-length 128 \
    --num-experts "$experts" --top-k "$top_k" --capacity-factor 2 \
    --hidden-size 2048 --warmup 1 --runs 1
}

run_expert() {
  local batch_size=$1
  local target="$RAW_ROOT/expert/B${batch_size}/regular"
  run_sample expert regular "$target" \
    ./build/example/moe/test_expert --parameters "$PARAMETERS" \
    --activation swiglu --input-dim 2048 --hidden-dim 1408 \
    --output-dim 2048 --batch-size "$batch_size"
}

progress "FORMAL SENSITIVITY BENCHMARK BEGIN gpu_uuid=$EXPECTED_GPU_UUID samples=1 methods=comparison-reuse+ccmm,ranking-independent+naive"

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

# The two sweeps require only five unique physical expert batches. Reuse B=16
# and B=32 from the main-result run. Reuse B=128 only if a valid source becomes
# available; otherwise attempt B=8, B=64, and B=128 once each.
for batch_size in 8 16 32 64 128; do
  source_log=
  note=
  case "$batch_size" in
    16)
      source_log="$MAIN_SOURCE_ROOT/raw/main/qwen/expert/regular/sample_01.log"
      note="exact SwiGLU D=2048,H=1408,B=16 regular-expert primitive"
      ;;
    32)
      source_log="$MAIN_SOURCE_ROOT/raw/main/deepseek/expert/regular/sample_01.log"
      note="exact SwiGLU D=2048,H=1408,B=32 regular-expert primitive"
      ;;
    128)
      source_log="$MAIN_SOURCE_ROOT/raw/main/deepseek/expert/shared/sample_01.log"
      note="same SwiGLU D=2048,H=1408,B=128 primitive; source role is shared"
      ;;
  esac
  target="$RAW_ROOT/expert/B${batch_size}/regular"
  if [[ -n $source_log ]] &&
     record_reuse expert regular "$target" "$source_log" "$note"; then
    continue
  fi
  run_expert "$batch_size"
done

progress "FORMAL SENSITIVITY BENCHMARK COMPLETE"
