#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "Usage: $0 /workspace/experiment-results/usenix27/RUN_ID" >&2
  exit 2
fi

RUN_ROOT=${1%/}
RAW_ROOT="$RUN_ROOT/raw/g_scalability"
COMMAND_LOG="$RUN_ROOT/commands.log"
PROGRESS_LOG="$RUN_ROOT/metadata/benchmark-progress.log"
BUILD_DIR=${BUILD_DIR:-build-moe32}
PARAMETERS=${PARAMETERS:-parameters/bootparam_40.json}
: "${EXPECTED_GPU_UUID:?Set EXPECTED_GPU_UUID to the physical GPU UUID}"

ROUTING_SOURCE_ROOT=${ROUTING_SOURCE_ROOT:-/workspace/experiment-results/round2/routing32_fused_20260811T180920Z}
DISPATCH_COMBINE_SOURCE_ROOT=${DISPATCH_COMBINE_SOURCE_ROOT:-/workspace/experiment-results/round2/remaining32_20260812}
SENSITIVITY_SOURCE_ROOT=${SENSITIVITY_SOURCE_ROOT:-$DISPATCH_COMBINE_SOURCE_ROOT}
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
fi

timestamp() {
  date -u +%Y-%m-%dT%H:%M:%SZ
}

progress() {
  printf '[%s] %s\n' "$(timestamp)" "$*" | tee -a "$PROGRESS_LOG"
}

write_reuse_manifest() {
  local manifest="$RUN_ROOT/reuse_manifest.tsv"
  if [[ -f "$manifest" ]]; then
    return
  fi

  {
    printf '%s\n' $'model\tgroup_size\tcomponent\tsource\tprovenance\tnote'
    printf 'qwen,deepseek\t64,128,256\tfrontend\t%s\tmeasured_cheddar32\tE_layout=64 frontend; independent of K\n' "$ROUTING_SOURCE_ROOT"
    printf 'qwen,deepseek\t64,128\trouting\t%s\tmeasured_cheddar32\tcomparison-reuse core plus shared frontend\n' "$ROUTING_SOURCE_ROOT"
    printf 'qwen,deepseek\t256\trouting\tdocs/round2/usenix27_routing_microbenchmark_results.md\tderived_oom_scale\t32-bit run OOM; scaled from measured G=128 using audited round-1 growth ratio\n'
    printf 'qwen,deepseek\t64,128,256\tdispatch,combine\t%s\tmeasured_cheddar32\tCCMM one-process samples\n' "$DISPATCH_COMBINE_SOURCE_ROOT"
    printf 'qwen\t64\tregular_expert\t%s B=8\tmeasured_cheddar32\tD=2048,H=1408,SwiGLU\n' "$SENSITIVITY_SOURCE_ROOT"
    printf 'qwen\t128\tregular_expert\t%s B=16\tmeasured_cheddar32\tD=2048,H=1408,SwiGLU\n' "$MAIN_SOURCE_ROOT"
    printf 'qwen\t256\tregular_expert\t%s qwen B=16\tderived_rank_blocks\tD=2048,H=1408,SwiGLU; B16 core x2\n' "$MAIN_SOURCE_ROOT"
    printf 'qwen\t512\tregular_expert\t%s qwen B=16\tderived_rank_blocks\tD=2048,H=1408,SwiGLU; B16 core x4\n' "$MAIN_SOURCE_ROOT"
    printf 'deepseek\t64\tregular_expert\t%s qwen B=16\tmeasured_cheddar32\tD=2048,H=1408,SwiGLU; same physical geometry\n' "$MAIN_SOURCE_ROOT"
    printf 'deepseek\t128\tregular_expert\t%s qwen B=16\tderived_rank_blocks\tD=2048,H=1408,SwiGLU; B16 core x2\n' "$MAIN_SOURCE_ROOT"
    printf 'deepseek\t256\tregular_expert\t%s qwen B=16\tderived_rank_blocks\tD=2048,H=1408,SwiGLU; B16 core x4\n' "$MAIN_SOURCE_ROOT"
    printf 'deepseek\t512\tregular_expert\t%s qwen B=16\tderived_rank_blocks\tD=2048,H=1408,SwiGLU; B16 core x8\n' "$MAIN_SOURCE_ROOT"
    printf 'qwen,deepseek\t128\tshared_expert\t%s\tderived_oom_scale\tstandalone encrypted runs OOM before core timing\n' "$MAIN_SOURCE_ROOT"
  } > "$manifest"
}

validate_sample() {
  local component=$1
  local output=$2
  case "$component" in
    frontend)
      grep -q '^\[Result\] PASS$' "$output" &&
        grep -q 'frontend_total_ms=' "$output"
      ;;
    routing)
      [[ $(grep -c '^\[Benchmark\] measured 1/1 = ' "$output" || true) -eq 1 ]] &&
        grep -q '^\[Verification\] accuracy=.*(100.00%), false_positive=0, false_negative=0$' \
          "$output"
      ;;
    dispatch)
      grep -q '^\[Benchmark\] ccmm samples=' "$output" &&
        grep -q '^\[ccmm\] .* result=PASS$' "$output"
      ;;
    combine)
      grep -q '^\[Benchmark\] combine_ccmm samples=' "$output" &&
        grep -q '^\[Correctness\] ccmm_exact .* result=PASS$' "$output" &&
        [[ $(grep -c '^\[Boundary\] .* result=PASS$' "$output" || true) -ge 2 ]]
      ;;
    expert)
      grep -q '^\[Timing\] .* core_ms=' "$output" &&
        grep -q '^\[Result\] numerical_correctness=PASS' "$output"
      ;;
    *)
      return 1
      ;;
  esac
}

run_sample() {
  local component=$1
  local point=$2
  local sample=$3
  shift 3

  local output_dir="$RAW_ROOT/$component/$point"
  local output="$output_dir/sample_${sample}.log"
  local partial="$output.partial"
  local point_skip="$output_dir/POINT_SKIPPED"
  mkdir -p "$output_dir"

  if [[ -f "$point_skip" ]]; then
    progress "SKIP_POINT component=$component point=$point reason=$(<"$point_skip")"
    return
  fi
  if [[ -f "$output" ]]; then
    progress "SKIP component=$component point=$point sample=$sample"
    return
  fi
  if compgen -G "${output%.log}.failed_*" > /dev/null; then
    progress "SKIP_FAILED component=$component point=$point sample=$sample"
    return
  fi
  if [[ -e "$partial" ]]; then
    local interrupted="${output%.log}.interrupted_$(date -u +%Y%m%dT%H%M%SZ)"
    mv "$partial" "$interrupted"
    progress "RETRY component=$component point=$point sample=$sample archived=$interrupted"
  fi

  printf '[%s] component=%q point=%q sample=%q command=' \
    "$(timestamp)" "$component" "$point" "$sample" >> "$COMMAND_LOG"
  printf '%q ' "$@" >> "$COMMAND_LOG"
  printf '\n' >> "$COMMAND_LOG"
  progress "START component=$component point=$point sample=$sample"

  local status=0
  "$@" > "$partial" 2>&1 || status=$?
  if [[ $status -ne 0 ]]; then
    local failed_log="${output%.log}.failed_exit${status}"
    if grep -Eqi 'out_of_memory|cudaErrorMemoryAllocation|std::bad_alloc' "$partial"; then
      failed_log="${output%.log}.failed_oom"
      printf '%s\n' 'UNSUPPORTED(runtime OOM on selected GPU)' \
        > "$point_skip"
    fi
    mv "$partial" "$failed_log"
    printf '[%s] status=%d log=%s\n' "$(timestamp)" "$status" \
      "$failed_log" >> "$COMMAND_LOG"
    progress "FAIL_CONTINUE component=$component point=$point sample=$sample exit=$status log=$failed_log"
    return
  fi
  if ! validate_sample "$component" "$partial"; then
    local failed_log="${output%.log}.failed_validation"
    mv "$partial" "$failed_log"
    printf '[%s] status=validation-failed log=%s\n' "$(timestamp)" \
      "$failed_log" >> "$COMMAND_LOG"
    progress "FAIL_CONTINUE component=$component point=$point sample=$sample validation log=$failed_log"
    return
  fi

  mv "$partial" "$output"
  printf '[%s] status=0 log=%s\n' "$(timestamp)" "$output" \
    >> "$COMMAND_LOG"
  progress "DONE component=$component point=$point sample=$sample"
}

write_reuse_manifest

SAMPLES=(01)

progress "FORMAL G SCALABILITY MISSING-POINT BENCHMARK BEGIN gpu_uuid=$EXPECTED_GPU_UUID build_dir=$BUILD_DIR parameters=$PARAMETERS samples=${#SAMPLES[@]}"

# Qwen E=60 pads to the same physical E_layout=64 frontend as DeepSeek.
# Frontend is independent of K, so this one point is shared by both models.
for sample in "${SAMPLES[@]}"; do
  run_sample frontend E64_G512 "$sample" \
    "$BUILD_DIR/example/moe/test_softmax" \
    --parameters "$PARAMETERS" --skip-routing --input-dim 2048 \
    --num-experts 64 --sequence-length 512 --top-k 4 --capacity-factor 2
done

# Round 2 already retried G=256 and confirmed OOM for both physical routing
# shapes. Keep the documented derived values and only attempt the missing
# G=512 points here.
for point_spec in \
    'qwen_G512 64 4 512' 'deepseek_G512 64 8 512'; do
  read -r point experts routing_top_k group_size <<< "$point_spec"
  for sample in "${SAMPLES[@]}"; do
    run_sample routing "$point" "$sample" \
      "$BUILD_DIR/example/moe/test_routing" \
      --parameters "$PARAMETERS" --sequence-length "$group_size" \
      --num-experts "$experts" --top-k "$routing_top_k" --capacity-factor 2 \
      --warmup-runs 1 --runs 1 --separated-scores
  done
done

# G<=256 CCMM Dispatch/Combine points are measured by the round-2 one-sample
# dispatch/combine runner launched before this script.
for point_spec in 'qwen_G512 64 4' 'deepseek_G512 64 6'; do
  read -r point experts top_k <<< "$point_spec"
  for component in dispatch combine; do
    for sample in "${SAMPLES[@]}"; do
      run_sample "$component" "$point" "$sample" \
        "$BUILD_DIR/example/moe/test_$component" --method ccmm \
        --parameters "$PARAMETERS" --sequence-length 512 \
        --num-experts "$experts" --top-k "$top_k" --capacity-factor 2 \
        --hidden-size 2048 --warmup 1 --runs 1
    done
  done
done

# DeepSeek H=1408/B=64 and all H=1408/B=128 Expert shapes already have
# audited OOM logs. Qwen H=5632/B=128 also OOMs. The only smaller, previously
# untried Shared Expert shape is Qwen at G=64, so attempt it once.
run_sample expert qwen_shared_G64 01 \
  "$BUILD_DIR/example/moe/test_expert" --parameters "$PARAMETERS" \
  --activation swiglu --input-dim 2048 --hidden-dim 5632 \
  --output-dim 2048 --batch-size 64

nvidia-smi -q > "$RUN_ROOT/metadata/nvidia-smi-q-after.txt"
if find "$RAW_ROOT" -type f \
    \( -name '*.failed_*' -o -name POINT_SKIPPED \) -print -quit \
    | grep -q .; then
  : > "$RUN_ROOT/BENCHMARK_COMPLETED_WITH_UNSUPPORTED_POINTS"
  progress "FORMAL G SCALABILITY BENCHMARK COMPLETE with unsupported or failed points"
else
  : > "$RUN_ROOT/BENCHMARK_COMPLETE"
  progress "FORMAL G SCALABILITY BENCHMARK COMPLETE"
fi
