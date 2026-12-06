#!/usr/bin/env bash
set -euo pipefail

RUN_MODE=${RUN_MODE:-fill}
if [[ $# -ge 2 && $1 == --mode ]]; then
  RUN_MODE=$2
  shift 2
fi
if [[ $# -ne 1 || ($RUN_MODE != fill && $RUN_MODE != full) ]]; then
  echo "Usage: $0 [--mode fill|full] /workspace/experiment-results/RUN_ID" >&2
  exit 2
fi

RUN_ROOT=${1%/}
if [[ -e $RUN_ROOT && ! -d $RUN_ROOT ]]; then
  echo "Result root exists but is not a directory: $RUN_ROOT" >&2
  exit 2
fi
if [[ $RUN_MODE == full && -d $RUN_ROOT ]] &&
    find "$RUN_ROOT" -mindepth 1 -print -quit | grep -q .; then
  echo "Full mode requires a new or empty result root: $RUN_ROOT" >&2
  exit 2
fi

RAW_ROOT="$RUN_ROOT/raw/main"
COMMAND_LOG="$RUN_ROOT/commands.log"
PROGRESS_LOG="$RUN_ROOT/metadata/benchmark-progress.log"
BUILD_DIR=${BUILD_DIR:-build-moe32}
PARAMETERS=${PARAMETERS:-parameters/bootparam_40.json}
MODELS=${MODELS:-qwen,deepseek,gpt_style,granite,qwen3}
RUN_SHARED_EXPERT=${RUN_SHARED_EXPERT:-1}
: "${EXPECTED_GPU_UUID:?Set EXPECTED_GPU_UUID to the physical GPU UUID}"

if [[ $RUN_SHARED_EXPERT != 0 && $RUN_SHARED_EXPERT != 1 ]]; then
  echo "RUN_SHARED_EXPERT must be 0 or 1" >&2
  exit 2
fi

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

model_enabled() {
  [[ ",$MODELS," == *",$1,"* ]]
}

archive_attempt() {
  local path=$1
  local reason=$2
  local history_dir
  history_dir="$(dirname "$path")/attempt-history"
  mkdir -p "$history_dir"
  ARCHIVED_ATTEMPT="$history_dir/$(basename "$path").${reason}_$(date -u +%Y%m%dT%H%M%SZ)"
  mv -- "$path" "$ARCHIVED_ATTEMPT"
}

validate_sample() {
  local component=$1
  local method=$2
  local output=$3
  local model=$4
  if [[ $method == interleaved-jkls ]]; then
    grep -Fxq '[Baseline] independent interleaved JKLS' "$output" || return 1
    method=ccmm
  fi
  case "$component:$method" in
    frontend:softmax)
      grep -q '^\[Result\] PASS$' "$output" &&
        grep -q 'frontend_total_ms=' "$output"
      ;;
    routing:comparison-reuse)
      [[ $(grep -c '^\[Benchmark\] measured 1/1 = ' "$output" || true) -eq 1 ]] &&
        grep -q '^\[Verification\] accuracy=.*false_positive=0, false_negative=0$' \
          "$output" &&
        { [[ $model != qwen ]] ||
          grep -q '^Cheddar MoE comparison-reuse routing: .*experts_model=64,' \
            "$output"; }
      ;;
    routing:ranking-independent)
      grep -q '^\[Benchmark\] ranking-independent routing seconds=' "$output" &&
        grep -q '^\[Verification\] ranking-independent support_errors=0' \
          "$output" &&
        { [[ $model != qwen ]] ||
          grep -q '^Cheddar ranking-independent routing baseline .*E_model=64,' \
            "$output"; }
      ;;
    dispatch:ccmm)
      grep -q '^\[Benchmark\] ccmm samples=' "$output" &&
        grep -q '^\[ccmm\] .* result=PASS$' "$output"
      ;;
    combine:ccmm)
      grep -q '^\[Benchmark\] combine_ccmm samples=' "$output" &&
        grep -q '^\[Correctness\] ccmm_exact .* result=PASS$' "$output" &&
        [[ $(grep -c '^\[Boundary\] .* result=PASS$' "$output" || true) -ge 2 ]]
      ;;
    expert:regular|expert:shared)
      grep -q '^\[Timing\] .* core_ms=' "$output" &&
        grep -q '^\[Result\] numerical_correctness=PASS' "$output" &&
        grep -q '^\[ExpertAggregate\] .* result=PASS$' "$output"
      ;;
    *)
      return 1
      ;;
  esac
}

run_sample() {
  local model=$1
  local component=$2
  local method=$3
  local sample_id=$4
  shift 4

  local output_dir="$RAW_ROOT/$model/$component/$method"
  local output="$output_dir/sample_${sample_id}.log"
  local partial="$output.partial"
  mkdir -p "$output_dir"

  if [[ -f $output ]]; then
    if validate_sample "$component" "$method" "$output" "$model"; then
      progress "SKIP_VALID model=$model component=$component method=$method sample=$sample_id"
      return
    fi
    archive_attempt "$output" invalid
    progress "RETRY_INVALID model=$model component=$component method=$method sample=$sample_id archived=$ARCHIVED_ATTEMPT"
  fi
  if [[ -e $partial ]]; then
    archive_attempt "$partial" interrupted
    progress "RETRY_PARTIAL model=$model component=$component method=$method sample=$sample_id archived=$ARCHIVED_ATTEMPT"
  fi
  if compgen -G "${output%.log}.failed_*" > /dev/null; then
    local failed
    for failed in "${output%.log}.failed_"*; do
      archive_attempt "$failed" failed
      progress "RETRY_FAILED model=$model component=$component method=$method sample=$sample_id archived=$ARCHIVED_ATTEMPT"
    done
  fi

  printf '[%s] model=%q component=%q method=%q sample=%q command=' \
    "$(timestamp)" "$model" "$component" "$method" "$sample_id" \
    >> "$COMMAND_LOG"
  printf '%q ' "$@" >> "$COMMAND_LOG"
  printf '\n' >> "$COMMAND_LOG"
  progress "START model=$model component=$component method=$method sample=$sample_id"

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
    progress "FAIL_CONTINUE model=$model component=$component method=$method sample=$sample_id exit=$status log=$failed_log"
    ((FAILURES += 1))
    return
  fi
  if ! validate_sample "$component" "$method" "$partial" "$model"; then
    local failed_log="${output%.log}.failed_validation"
    mv "$partial" "$failed_log"
    printf '[%s] status=validation-failed log=%s\n' "$(timestamp)" \
      "$failed_log" >> "$COMMAND_LOG"
    progress "FAIL_CONTINUE model=$model component=$component method=$method sample=$sample_id validation log=$failed_log"
    ((FAILURES += 1))
    return
  fi

  mv "$partial" "$output"
  printf '[%s] status=0 log=%s\n' "$(timestamp)" "$output" \
    >> "$COMMAND_LOG"
  progress "DONE model=$model component=$component method=$method sample=$sample_id"
}

run_frontend() {
  local model=$1 experts=$2 top_k=$3 input_dim=$4 sample=$5
  run_sample "$model" frontend softmax "$sample" \
    "$BUILD_DIR/example/moe/test_softmax" \
    --parameters "$PARAMETERS" --skip-routing --input-dim "$input_dim" \
    --num-experts "$experts" --sequence-length 128 --top-k "$top_k" \
    --capacity-factor 2
}

run_routing() {
  local model=$1 method=$2 experts=$3 top_k=$4 sample=$5
  if [[ $method == comparison-reuse ]]; then
    run_sample "$model" routing "$method" "$sample" \
      "$BUILD_DIR/example/moe/test_routing" \
      --parameters "$PARAMETERS" --sequence-length 128 \
      --num-experts "$experts" --top-k "$top_k" --capacity-factor 2 \
      --warmup-runs 1 --runs 1 --separated-scores
  else
    run_sample "$model" routing "$method" "$sample" \
      "$BUILD_DIR/example/moe/test_routing_ranking_independent" \
      --parameter "$PARAMETERS" --sequence-length 128 \
      --num-experts "$experts" --top-k "$top_k" --capacity-factor 2 \
      --separated-scores
  fi
}

run_sparse() {
  local model=$1 component=$2 method=$3 experts=$4 top_k=$5 hidden_size=$6
  local sample=$7
  shift 7
  run_sample "$model" "$component" "$method" "$sample" \
    "$BUILD_DIR/example/moe/test_$component" --method ccmm "$@" \
    --parameters "$PARAMETERS" --sequence-length 128 \
    --num-experts "$experts" --top-k "$top_k" --capacity-factor 2 \
    --hidden-size "$hidden_size" --warmup 1 --runs 1
}

run_expert_with_multiplier() {
  local physical_batch=$1
  local core_multiplier=$2
  shift 2

  "$@" | awk -v physical_batch="$physical_batch" \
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
               physical_batch * core_multiplier, physical_batch,
               core_multiplier, core_ms, core_ms * core_multiplier)
      }
    '
}

run_expert() {
  local model=$1 role=$2 activation=$3 input_dim=$4 hidden_dim=$5
  local batch_size=$6 core_multiplier=$7 sample=$8
  run_sample "$model" expert "$role" "$sample" \
    run_expert_with_multiplier "$batch_size" "$core_multiplier" \
    "$BUILD_DIR/example/moe/test_expert" --parameters "$PARAMETERS" \
    --activation "$activation" --input-dim "$input_dim" \
    --hidden-dim "$hidden_dim" --output-dim "$input_dim" \
    --batch-size "$batch_size"
}

SAMPLES=(01)
FAILURES=0

progress "FORMAL MAIN RESULT BENCHMARK BEGIN mode=$RUN_MODE gpu_uuid=$EXPECTED_GPU_UUID samples=${#SAMPLES[@]} models=$MODELS build_dir=$BUILD_DIR parameters=$PARAMETERS methods=comparison-reuse+ccmm,ranking-independent+interleaved-jkls"

for sample in "${SAMPLES[@]}"; do
  if model_enabled qwen; then
    run_expert qwen regular swiglu 2048 1408 16 1 "$sample"
    if [[ $RUN_SHARED_EXPERT == 1 ]]; then
      run_expert qwen shared swiglu 2048 5632 128 1 "$sample"
    fi
  fi
  if model_enabled deepseek; then
    # Rank-blocked DeepSeek has two physical B16 blocks per semantic expert.
    run_expert deepseek regular swiglu 2048 1408 16 2 "$sample"
    if [[ $RUN_SHARED_EXPERT == 1 ]]; then
      run_expert deepseek shared swiglu 2048 1408 128 1 "$sample"
    fi
  fi
  if model_enabled gpt_style; then
    run_expert gpt_style regular gelu 768 3072 32 1 "$sample"
  fi
  if model_enabled granite; then
    run_expert granite regular swiglu 1024 512 64 1 "$sample"
  fi
  if model_enabled qwen3; then
    run_expert qwen3 regular swiglu 2048 768 16 1 "$sample"
  fi
done

for model_spec in \
    'qwen 60 64 4 4 2048' \
    'deepseek 64 64 6 8 2048' \
    'gpt_style 8 8 1 1 768' \
    'granite 32 32 8 8 1024' \
    'qwen3 128 128 8 8 2048'; do
  read -r model experts routing_experts top_k routing_top_k hidden_size \
    <<< "$model_spec"
  if ! model_enabled "$model"; then
    continue
  fi
  for sample in "${SAMPLES[@]}"; do
    run_frontend "$model" "$experts" "$top_k" "$hidden_size" "$sample"
    run_routing "$model" comparison-reuse "$routing_experts" "$routing_top_k" \
      "$sample"
    run_routing "$model" ranking-independent "$routing_experts" "$routing_top_k" \
      "$sample"
    for component in dispatch combine; do
      run_sparse "$model" "$component" ccmm "$experts" "$top_k" \
        "$hidden_size" "$sample"
      run_sparse "$model" "$component" interleaved-jkls "$experts" "$top_k" \
        "$hidden_size" "$sample" --independent-jkls
    done
  done
done

if ((FAILURES > 0)); then
  progress "FORMAL MAIN RESULT BENCHMARK COMPLETE_WITH_FAILURES failures=$FAILURES"
  exit 1
fi
progress "FORMAL MAIN RESULT BENCHMARK COMPLETE"
