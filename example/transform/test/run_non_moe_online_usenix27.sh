#!/usr/bin/env bash

set -euo pipefail
export LC_ALL=C

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/../../.." && pwd)"
cd "$ROOT_DIR"

EXPECTED_PARAMETER_SHA256="a54027c59166d3e28c02fd619d9e7eea4fc2b14524b32c789aee60b114686e2e"
EXPECTED_GPU_UUID="${EXPECTED_GPU_UUID:-GPU-9fbfd9af-03a4-2a2c-f843-d3ec9292d3d5}"
PARAMETER_PATH="${PARAMETER_PATH:-$ROOT_DIR/parameters/bootparam_40.json}"
BUILD_DIR="${BUILD_DIR:-$ROOT_DIR/build-transformer32}"
BUILD_JOBS="${BUILD_JOBS:-2}"
WARMUP_RUNS="${WARMUP_RUNS:-1}"
MEASURED_RUNS="${MEASURED_RUNS:-1}"
RUN_DIR="${1:-$ROOT_DIR/artifacts/transformer_parameter_coverage/non_moe_online_usenix27/run_$(date -u +%Y%m%dT%H%M%SZ)}"

if [[ "$(basename "${RUN_DIR%/}")" != run_* ]]; then
  echo "RUN_DIR must include a final run_* directory, not only its parent" >&2
  echo "Received: $RUN_DIR" >&2
  exit 2
fi

if [[ ! "$BUILD_JOBS" =~ ^[12]$ ]]; then
  echo "BUILD_JOBS must be 1 or 2; refusing a high-parallelism build" >&2
  exit 2
fi
if [[ ! "$WARMUP_RUNS" =~ ^[0-9]+$ ]] ||
   [[ ! "$MEASURED_RUNS" =~ ^[1-9][0-9]*$ ]]; then
  echo "WARMUP_RUNS must be non-negative and MEASURED_RUNS must be positive" >&2
  exit 2
fi

mapfile -t visible_gpu_uuids < <(
  nvidia-smi --query-gpu=uuid --format=csv,noheader,nounits |
    sed '/^[[:space:]]*$/d'
)
if (( ${#visible_gpu_uuids[@]} != 1 )); then
  echo "Exactly one GPU must be visible; found ${#visible_gpu_uuids[@]}" >&2
  exit 2
fi
if [[ "${visible_gpu_uuids[0]}" != "$EXPECTED_GPU_UUID" ]]; then
  echo "Visible GPU is ${visible_gpu_uuids[0]}, expected $EXPECTED_GPU_UUID" >&2
  exit 2
fi

parameter_sha256="$(sha256sum "$PARAMETER_PATH" | awk '{print $1}')"
if [[ "$parameter_sha256" != "$EXPECTED_PARAMETER_SHA256" ]]; then
  echo "Parameter hash mismatch: $parameter_sha256" >&2
  exit 2
fi

mkdir -p "$RUN_DIR/raw"
RUN_DIR="$(realpath "$RUN_DIR")"
COMMAND_LOG="$RUN_DIR/commands.log"
METADATA_FILE="$RUN_DIR/metadata.env"

source_fingerprint="$({
  find example/transform include src -type f \
    ! -path 'example/transform/test/run_non_moe_online_usenix27.sh' -print0
  printf '%s\0' CMakeLists.txt
} | sort -z | xargs -0 sha256sum | sha256sum | awk '{print $1}')"

if [[ -f "$METADATA_FILE" ]]; then
  stored_fingerprint="$(awk -F= '$1 == "SOURCE_FINGERPRINT" {print $2}' "$METADATA_FILE")"
  stored_parameter="$(awk -F= '$1 == "PARAMETER_SHA256" {print $2}' "$METADATA_FILE")"
  stored_gpu="$(awk -F= '$1 == "GPU_UUID" {print $2}' "$METADATA_FILE")"
  if [[ "$stored_fingerprint" != "$source_fingerprint" ]] ||
     [[ "$stored_parameter" != "$parameter_sha256" ]] ||
     [[ "$stored_gpu" != "$EXPECTED_GPU_UUID" ]]; then
    echo "Run metadata changed; use a new RUN_DIR instead of mixing samples" >&2
    exit 2
  fi
else
  {
    echo "RUN_ID=$(basename "$RUN_DIR")"
    echo "GPU_UUID=$EXPECTED_GPU_UUID"
    echo "PARAMETER_PATH=$PARAMETER_PATH"
    echo "PARAMETER_SHA256=$parameter_sha256"
    echo "SOURCE_FINGERPRINT=$source_fingerprint"
    echo "WARMUP_RUNS=$WARMUP_RUNS"
    echo "MEASURED_RUNS=$MEASURED_RUNS"
    echo "BUILD_JOBS=$BUILD_JOBS"
    echo "TRANSFORM_WORD_BITS=32"
    nvidia-smi --query-gpu=name,driver_version,memory.total \
      --format=csv,noheader,nounits | sed 's/^/GPU_INFO=/'
  } > "$METADATA_FILE"
fi

log_command() {
  printf '[%s] ' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$COMMAND_LOG"
  printf '%q ' "$@" >> "$COMMAND_LOG"
  printf '\n' >> "$COMMAND_LOG"
}

ensure_gpu_idle() {
  local compute_pids
  compute_pids="$(nvidia-smi --query-compute-apps=pid \
    --format=csv,noheader,nounits | sed '/^[[:space:]]*$/d')"
  if [[ -n "$compute_pids" ]]; then
    echo "GPU 7 is not idle; compute PIDs: $compute_pids" >&2
    exit 2
  fi
}

ensure_gpu_idle
configure_command=(
  cmake -S "$ROOT_DIR" -B "$BUILD_DIR"
  -DCMAKE_BUILD_TYPE=Release
  -DCMAKE_CUDA_ARCHITECTURES=80
  -DENABLE_EXTENSION=ON
  -DBUILD_UNITTEST=OFF
  -DBUILD_MOE_EXAMPLE=OFF
  -DBUILD_TRANSFORM_EXAMPLE=ON
  -DTRANSFORM_WORD_BITS=32
)
log_command "${configure_command[@]}"
"${configure_command[@]}"
build_command=(
  cmake --build "$BUILD_DIR" --parallel "$BUILD_JOBS" --target
  test_rmsnorm test_pcmm test_rope test_ccmm test_softmax
  test_online_primitives
)
log_command "${build_command[@]}"
"${build_command[@]}"
ensure_gpu_idle

BIN_DIR="$BUILD_DIR/example/transform"
common_args=(
  --parameters "$PARAMETER_PATH"
  --warmup "$WARMUP_RUNS"
  --runs "$MEASURED_RUNS"
)

validate_log() {
  local log_path="$1"
  local expected_component="$2"
  grep -Fq "[OnlineTiming] component=$expected_component " "$log_path" &&
    grep -Fq "scope=pure_evaluate" "$log_path" &&
    grep -Fq "warmup_excluded=true" "$log_path" &&
    grep -Fq "prepare_excluded=true" "$log_path" &&
    grep -Fq "keygen_excluded=true" "$log_path" &&
    grep -Fq "encode_excluded=true" "$log_path" &&
    grep -Eq '^\[Verification\].*nonfinite=0' "$log_path" &&
    grep -Fq "[CaseStatus] correctness=PASS" "$log_path"
}

FAILED_CASES=()

run_case() {
  local case_id="$1"
  local expected_component="$2"
  shift 2
  local final_log="$RUN_DIR/raw/$case_id.log"
  local ok_marker="$RUN_DIR/raw/$case_id.ok"
  local stamp
  stamp="$(date -u +%Y%m%dT%H%M%SZ)_$$"

  if [[ -f "$final_log" ]] && validate_log "$final_log" "$expected_component"; then
    touch "$ok_marker"
    echo "[Skip] $case_id already passed"
    return 0
  fi
  local recovered_log
  for recovered_log in "$RUN_DIR/raw/$case_id.failed_"*.log; do
    [[ -e "$recovered_log" ]] || continue
    if validate_log "$recovered_log" "$expected_component"; then
      mv "$recovered_log" "$final_log"
      touch "$ok_marker"
      echo "[Recover] $case_id passed; restored its previously misclassified log"
      return 0
    fi
  done
  if [[ -e "$final_log" ]]; then
    mv "$final_log" "$final_log.invalid_$stamp"
  fi
  if [[ -e "$ok_marker" ]]; then
    mv "$ok_marker" "$ok_marker.invalid_$stamp"
  fi

  ensure_gpu_idle
  local attempt_log="$RUN_DIR/raw/$case_id.attempt_$stamp.log"
  echo "[Run] $case_id"
  log_command "$@"
  set +e
  "$@" 2>&1 | tee "$attempt_log"
  local command_status=${PIPESTATUS[0]}
  set -e
  if (( command_status == 0 )); then
    echo "[CaseStatus] correctness=PASS case=$case_id" | tee -a "$attempt_log"
  else
    echo "[CaseStatus] correctness=FAIL case=$case_id exit_code=$command_status" |
      tee -a "$attempt_log"
  fi

  if (( command_status == 0 )) &&
     validate_log "$attempt_log" "$expected_component"; then
    mv "$attempt_log" "$final_log"
    touch "$ok_marker"
    return 0
  fi

  mv "$attempt_log" "$RUN_DIR/raw/$case_id.failed_$stamp.log"
  echo "Case $case_id failed; its log was preserved" >&2
  FAILED_CASES+=("$case_id")
  return 0
}

run_case rms_moe_l13 rmsnorm \
  "$BIN_DIR/test_rmsnorm" --profile moe2048 --input-level 13 \
  --benchmark-online "${common_args[@]}"
run_case rms_moe_l10 rmsnorm \
  "$BIN_DIR/test_rmsnorm" --profile moe2048 --input-level 10 \
  --benchmark-online "${common_args[@]}"
run_case rms_gpt_l13 rmsnorm \
  "$BIN_DIR/test_rmsnorm" --profile gpt_style --input-level 13 \
  --benchmark-online "${common_args[@]}"
run_case rms_gpt_l10 rmsnorm \
  "$BIN_DIR/test_rmsnorm" --profile gpt_style --input-level 10 \
  --benchmark-online "${common_args[@]}"
run_case rms_granite_l13 rmsnorm \
  "$BIN_DIR/test_rmsnorm" --profile granite --input-level 13 \
  --benchmark-online "${common_args[@]}"
run_case rms_granite_l10 rmsnorm \
  "$BIN_DIR/test_rmsnorm" --profile granite --input-level 10 \
  --benchmark-online "${common_args[@]}"

run_case pcmm_moe pcmm_block \
  "$BIN_DIR/test_pcmm" --profile moe2048 --output-dim 2048 --input-level 10 \
  --benchmark-online "${common_args[@]}"
run_case pcmm_gpt pcmm_block \
  "$BIN_DIR/test_pcmm" --profile gpt_style --output-dim 768 --input-level 10 \
  --benchmark-online "${common_args[@]}"
run_case pcmm_granite pcmm_block \
  "$BIN_DIR/test_pcmm" --profile granite --output-dim 1024 --input-level 10 \
  --benchmark-online "${common_args[@]}"

run_case rope_d128_normal rope \
  "$BIN_DIR/test_rope" --profile square128 --theta 1000000 \
  --operation normal --input-level 9 --benchmark-online "${common_args[@]}"
run_case rope_d128_fused rope_fused_k_transpose \
  "$BIN_DIR/test_rope" --profile square128 --theta 1000000 \
  --operation fused --input-level 9 --benchmark-online "${common_args[@]}"
run_case rope_d64_normal rope \
  "$BIN_DIR/test_rope" --profile gpt_style --theta 10000 \
  --operation normal --input-level 9 --benchmark-online "${common_args[@]}"
run_case rope_d64_fused rope_fused_k_transpose \
  "$BIN_DIR/test_rope" --profile gpt_style --theta 10000 \
  --operation fused --input-level 9 --benchmark-online "${common_args[@]}"

run_case ccmm_d128_l8 qk_transpose_ccmm \
  "$BIN_DIR/test_ccmm" --profile square128 --input-level 8 \
  --benchmark-online "${common_args[@]}"
run_case ccmm_d128_l9 softmax_v_ccmm \
  "$BIN_DIR/test_ccmm" --profile square128 --input-level 9 \
  --benchmark-online "${common_args[@]}"
run_case ccmm_d64_l8 qk_transpose_ccmm \
  "$BIN_DIR/test_ccmm" --profile rect64 --input-level 8 \
  --benchmark-online "${common_args[@]}"
run_case ccmm_d64_l9 softmax_v_ccmm \
  "$BIN_DIR/test_ccmm" --profile rect64 --input-level 9 \
  --benchmark-online "${common_args[@]}"

run_case softmax_l10 attention_softmax \
  "$BIN_DIR/test_softmax" --profile rect64 --input-level 10 \
  --benchmark-online "${common_args[@]}"

for level in 4 5 6 9; do
  run_case "bootstrap_l$level" bootstrap \
    "$BIN_DIR/test_online_primitives" --profile rect64 \
    --operation bootstrap --input-level "$level" "${common_args[@]}"
done
run_case leveldown_10_9 leveldown \
  "$BIN_DIR/test_online_primitives" --profile rect64 \
  --operation leveldown --input-level 10 --output-level 9 \
  "${common_args[@]}"
run_case leveldown_13_9 leveldown \
  "$BIN_DIR/test_online_primitives" --profile rect64 \
  --operation leveldown --input-level 13 --output-level 9 \
  "${common_args[@]}"
run_case residual_l9 residual \
  "$BIN_DIR/test_online_primitives" --profile rect64 \
  --operation residual --input-level 9 "${common_args[@]}"

if (( ${#FAILED_CASES[@]} != 0 )); then
  echo "All remaining cases were attempted, but these cases failed:" >&2
  printf '  %s\n' "${FAILED_CASES[@]}" >&2
  echo "Successful logs were retained. Resume with the same RUN_DIR to retry failures." >&2
  exit 1
fi

manifest_rows=(
  "rms_moe_l13,rmsnorm"
  "rms_moe_l10,rmsnorm"
  "rms_gpt_l13,rmsnorm"
  "rms_gpt_l10,rmsnorm"
  "rms_granite_l13,rmsnorm"
  "rms_granite_l10,rmsnorm"
  "pcmm_moe,pcmm_block"
  "pcmm_gpt,pcmm_block"
  "pcmm_granite,pcmm_block"
  "rope_d128_normal,rope"
  "rope_d128_fused,rope_fused_k_transpose"
  "rope_d64_normal,rope"
  "rope_d64_fused,rope_fused_k_transpose"
  "ccmm_d128_l8,qk_transpose_ccmm"
  "ccmm_d128_l9,softmax_v_ccmm"
  "ccmm_d64_l8,qk_transpose_ccmm"
  "ccmm_d64_l9,softmax_v_ccmm"
  "softmax_l10,attention_softmax"
  "bootstrap_l4,bootstrap"
  "bootstrap_l5,bootstrap"
  "bootstrap_l6,bootstrap"
  "bootstrap_l9,bootstrap"
  "leveldown_10_9,leveldown"
  "leveldown_13_9,leveldown"
  "residual_l9,residual"
)

extract_timing() {
  local log_path="$1"
  local expected_component="$2"
  awk -v expected="$expected_component" '
    $1 == "[OnlineTiming]" {
      component = ""
      logical_calls = ""
      mean_ms = ""
      for (field = 2; field <= NF; ++field) {
        split($field, item, "=")
        if (item[1] == "component") component = item[2]
        if (item[1] == "logical_calls") logical_calls = item[2]
        if (item[1] == "mean_ms") mean_ms = item[2]
      }
      if (component == expected) {
        print logical_calls, mean_ms
        exit
      }
    }
  ' "$log_path"
}

COMPONENT_CSV="$RUN_DIR/component_timings.csv"
echo "case_id,component,logical_calls,mean_ms,per_call_ms,raw_log" > "$COMPONENT_CSV"
for row in "${manifest_rows[@]}"; do
  IFS=, read -r case_id component <<< "$row"
  read -r logical_calls mean_ms < <(
    extract_timing "$RUN_DIR/raw/$case_id.log" "$component"
  )
  if [[ -z "${logical_calls:-}" ]] || [[ -z "${mean_ms:-}" ]]; then
    echo "Could not parse timing for $case_id" >&2
    exit 1
  fi
  per_call_ms="$(awk -v mean="$mean_ms" -v calls="$logical_calls" \
    'BEGIN {printf "%.9f", mean / calls}')"
  echo "$case_id,$component,$logical_calls,$mean_ms,$per_call_ms,raw/$case_id.log" \
    >> "$COMPONENT_CSV"
done

MODEL_CSV="$RUN_DIR/model_totals.csv"
awk -F, '
  NR == 1 {next}
  {
    mean[$1] = $4
    per_call[$1] = $5
  }
  function emit(model, geometry, hidden, scores, rms13, rms10, pcmm_case,
                rope_normal, rope_fused, qk_case, softv_case, dhead,
                provenance, rms, pcmm, rope, qk, softmax, softv, boot,
                leveldown, residual, stitch, total) {
    rms = mean[rms13] + mean[rms10]
    pcmm = 4 * hidden * per_call[pcmm_case]
    rope = hidden * (per_call[rope_normal] + per_call[rope_fused])
    qk = scores * per_call[qk_case]
    softmax = scores * per_call["softmax_l10"]
    softv = scores * per_call[softv_case]
    if (dhead == 128) {
      boot = 2 * hidden * per_call["bootstrap_l6"] + \
             scores * per_call["bootstrap_l5"] + \
             scores * per_call["bootstrap_l4"] + \
             hidden * per_call["bootstrap_l9"]
      stitch = 0
    } else {
      boot = hidden * per_call["bootstrap_l6"] + \
             2 * scores * per_call["bootstrap_l4"] + \
             hidden * per_call["bootstrap_l5"] + \
             hidden * per_call["bootstrap_l9"]
      stitch = hidden * per_call["residual_l9"]
    }
    leveldown = scores * per_call["leveldown_10_9"] + \
                hidden * per_call["leveldown_13_9"]
    residual = hidden * per_call["residual_l9"]
    total = rms + pcmm + rope + qk + softmax + softv + boot + \
            leveldown + residual + stitch
    printf "%s,%s,%d,%d,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%s\n",
      model, geometry, hidden, scores, rms, pcmm, rope, qk, softmax, softv,
      boot, leveldown, residual, stitch, total, total / 1000.0,
      total / 128000.0, provenance
  }
  END {
    print "model,geometry,hidden_cts,score_cts,rmsnorm_ms,pcmm_ms,rope_ms,qk_ccmm_ms,softmax_ms,softmax_v_ccmm_ms,bootstrap_ms,leveldown_ms,residual_ms,stitch_add_ms,total_ms,total_s,seconds_per_token,provenance"
    emit("Qwen", "D2048_H16_d128", 8, 8,
         "rms_moe_l13", "rms_moe_l10", "pcmm_moe",
         "rope_d128_normal", "rope_d128_fused",
         "ccmm_d128_l8", "ccmm_d128_l9", 128,
         "measured_shared_geometry")
    emit("DeepSeek", "D2048_H16_d128", 8, 8,
         "rms_moe_l13", "rms_moe_l10", "pcmm_moe",
         "rope_d128_normal", "rope_d128_fused",
         "ccmm_d128_l8", "ccmm_d128_l9", 128,
         "measured_shared_geometry")
    emit("GPT-style", "D768_H12_d64", 3, 6,
         "rms_gpt_l13", "rms_gpt_l10", "pcmm_gpt",
         "rope_d64_normal", "rope_d64_fused",
         "ccmm_d64_l8", "ccmm_d64_l9", 64,
         "measured_powerformer_proxy")
    emit("Granite", "D1024_QH16_KVH8_d64", 4, 8,
         "rms_granite_l13", "rms_granite_l10", "pcmm_granite",
         "rope_d64_normal", "rope_d64_fused",
         "ccmm_d64_l8", "ccmm_d64_l9", 64,
         "measured_powerformer_proxy")
  }
' "$COMPONENT_CSV" > "$MODEL_CSV"

REPORT="$RUN_DIR/report.md"
{
  echo "# Non-MoE Pure Online Evaluate, 128 Tokens"
  echo
  echo "- Run ID: \`$(basename "$RUN_DIR")\`"
  echo "- GPU UUID: \`$EXPECTED_GPU_UUID\`"
  echo "- RNS word width: \`32-bit\` (\`TRANSFORM_WORD_BITS=32\`)"
  echo "- Parameters: \`bootparam_40.json\` (SHA256 \`$parameter_sha256\`)"
  echo "- Sampling: warmup $WARMUP_RUNS excluded, measured runs $MEASURED_RUNS"
  echo "- Scope: Evaluate only; prepare, compile, encode, key generation, H2D, encryption, and decryption excluded"
  echo "- Online bootstraps, level-down operations, residual adds, and d_head=64 stitch adds included"
  echo "- Fused K RoPE-transpose uses the library MinKS path because the full BSGS key set exceeds 80 GiB"
  echo
  echo "| Model | Geometry | RMSNorm+Attn. (s/128 tokens) | s/token | Provenance |"
  echo "|:---|:---|---:|---:|:---|"
  awk -F, 'NR > 1 {printf "| %s | %s | %.6f | %.9f | %s |\n", $1, $2, $16, $17, $18}' \
    "$MODEL_CSV"
  echo
  echo "Qwen and DeepSeek share the same encrypted kernel schedule; weights and RoPE theta change prepared plaintext values but not Evaluate calls. GPT-style and Granite use the migrated Powerformer-style RMSNorm plus RoPE-attention performance path. They are performance proxies, not claims of exact GPT-2 or Granite checkpoint semantics."
  echo
  echo "Detailed expansion is in \`component_timings.csv\`; every input row is gated by process correctness and a pure-online timing marker."
} > "$REPORT"

echo "Completed: $RUN_DIR"
echo "Model totals: $MODEL_CSV"
echo "Report: $REPORT"
