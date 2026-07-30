#!/usr/bin/env bash

set -euo pipefail

if [[ $# -ne 2 ]]; then
  echo "Usage: $0 ORIGINAL_DEBUG_DIR CHEDDAR_DEBUG_DIR" >&2
  exit 2
fi

original_dir=${1%/}
cheddar_dir=${2%/}

require_file() {
  if [[ ! -f $1 ]]; then
    echo "Missing debug CSV: $1" >&2
    exit 1
  fi
}

original_gate="$original_dir/gate_scores_matrix_128.csv"
cheddar_gate="$cheddar_dir/gate_scores.csv"
original_final="$original_dir/routing_mask_matrix_128_combined.csv"
cheddar_final="$cheddar_dir/routing_mask_combined.csv"
require_file "$original_gate"
require_file "$cheddar_gate"
require_file "$original_final"
require_file "$cheddar_final"

printf '%-25s %-19s %7s %12s %12s %10s\n' \
  checkpoint scope slots rmse max_abs decisions

compare_slots() {
  local label=$1
  local scope=$2
  local threshold=$3
  local original_csv="$original_dir/$4"
  local cheddar_csv="$cheddar_dir/$5"
  require_file "$original_csv"
  require_file "$cheddar_csv"

  awk -F, -v label="$label" -v scope="$scope" -v threshold="$threshold" '
    function selected(slot, layer, row, col) {
      if (scope == "stage1_row")
        return slot < 16384 && slot % 2048 < 128
      if (scope == "stage1_real_pairs")
        return layer < 8 && row < 8 && layer != row
      if (scope == "stage2_row")
        return slot % 4096 < 64
      if (scope == "stage2_offdiag")
        return row != col
      return 1
    }
    $1 !~ /^#/ && $1 != "slot" && selected($1 + 0, $3 + 0, $4 + 0, $5 + 0) {
      if (NR == FNR) {
        original[$1] = $6 + 0
        original_count++
      } else {
        if (!($1 in original)) {
          missing_original++
          next
        }
        difference = ($6 + 0) - original[$1]
        absolute = difference < 0 ? -difference : difference
        squared_error += difference * difference
        if (absolute > max_error) max_error = absolute
        if (threshold != "-" &&
            (($6 + 0 > threshold) != (original[$1] > threshold)))
          decision_mismatch++
        matched[$1] = 1
        count++
      }
    }
    END {
      for (slot in original)
        if (!(slot in matched)) missing_cheddar++
      if (count == 0 || missing_original || missing_cheddar) {
        printf "Comparison %s has count/mapping errors: compared=%d " \
               "missing_original=%d missing_cheddar=%d\n", \
               label, count, missing_original, missing_cheddar > "/dev/stderr"
        exit 1
      }
      decisions = threshold == "-" ? "-" : decision_mismatch + 0
      printf "%-25s %-19s %7d %12.5e %12.5e %10s\n", \
             label, scope, count, sqrt(squared_error / count), max_error, \
             decisions
    }
  ' "$original_csv" "$cheddar_csv"
}

compare_stage2_pairs() {
  local label=$1
  local left_block=$2
  local right_block=$3
  local original_csv="$original_dir/$4"
  local cheddar_csv="$cheddar_dir/$5"
  require_file "$original_csv"
  require_file "$cheddar_csv"

  awk -F, -v label="$label" -v left="$left_block" \
      -v right="$right_block" '
    FILENAME == ARGV[1] {
      if (FNR > 1) selected[$1 SUBSEP $2] = $4 + 0
      next
    }
    FILENAME == ARGV[2] && $1 !~ /^#/ && $1 != "slot" &&
        !(left == right && $4 == $5) &&
        (selected[$3 SUBSEP (left * 64 + $5)] ||
         selected[$3 SUBSEP (right * 64 + $4)]) {
      original[$1] = $6 + 0
      next
    }
    FILENAME == ARGV[3] && $1 !~ /^#/ && $1 != "slot" &&
        ($1 in original) {
      difference = ($6 + 0) - original[$1]
      absolute = difference < 0 ? -difference : difference
      squared_error += difference * difference
      if (absolute > max_error) max_error = absolute
      if ((($6 + 0) > 0.5) != (original[$1] > 0.5))
        decision_mismatch++
      count++
    }
    END {
      if (!count) exit 1
      printf "%-25s %-19s %7d %12.5e %12.5e %10d\n", \
             label, "selected_pairs", count, \
             sqrt(squared_error / count), max_error, decision_mismatch + 0
    }
  ' "$original_gate" "$original_csv" "$cheddar_csv"
}

compare_selected_win_counts() {
  local label=$1
  local block=$2
  local original_csv="$original_dir/$3"
  local cheddar_csv="$cheddar_dir/$4"
  require_file "$original_csv"
  require_file "$cheddar_csv"

  awk -F, -v label="$label" -v block="$block" '
    FILENAME == ARGV[1] {
      if (FNR > 1) selected[$1 SUBSEP $2] = $4 + 0
      next
    }
    FILENAME == ARGV[2] && $1 !~ /^#/ && $1 != "slot" && $4 == 0 &&
        selected[$3 SUBSEP (block * 64 + $5)] {
      original[$1] = $6 + 0
      next
    }
    FILENAME == ARGV[3] && $1 !~ /^#/ && $1 != "slot" &&
        ($1 in original) {
      difference = ($6 + 0) - original[$1]
      absolute = difference < 0 ? -difference : difference
      squared_error += difference * difference
      if (absolute > max_error) max_error = absolute
      count++
    }
    END {
      if (!count) exit 1
      printf "%-25s %-19s %7d %12.5e %12.5e %10s\n", \
             label, "selected_tokens", count, \
             sqrt(squared_error / count), max_error, "-"
    }
  ' "$original_gate" "$original_csv" "$cheddar_csv"
}

summarize_output() {
  local implementation=$1
  local expected_column=$2
  local rank_block_0="$3"
  local rank_block_1="$4"
  local scored_block_0="$5"
  local scored_block_1="$6"
  require_file "$rank_block_0"
  require_file "$rank_block_1"
  require_file "$scored_block_0"
  require_file "$scored_block_1"

  awk -F, -v implementation="$implementation" \
      -v expected_column="$expected_column" '
    FILENAME == ARGV[1] {
      if (FNR > 1) {
        key = $1 SUBSEP $2
        score[key] = $3 + 0
        expected[key] = $expected_column + 0
      }
      next
    }
    (FILENAME == ARGV[2] || FILENAME == ARGV[3]) &&
        $1 !~ /^#/ && $1 != "slot" {
      block = FILENAME == ARGV[2] ? 0 : 1
      key = $3 SUBSEP (block * 64 + $5)
      value = $6 + 0
      rank_sum[key] += value
      if (value > 0.5) dominant_rows[key]++
      if (!(key in largest) || value > largest[key]) {
        second_largest[key] = largest[key]
        largest[key] = value
      } else if (!(key in second_largest) || value > second_largest[key]) {
        second_largest[key] = value
      }
      next
    }
    (FILENAME == ARGV[4] || FILENAME == ARGV[5]) &&
        $1 !~ /^#/ && $1 != "slot" {
      block = FILENAME == ARGV[4] ? 0 : 1
      key = $3 SUBSEP (block * 64 + $5)
      scored_sum[key] += $6 + 0
    }
    END {
      for (key in expected) {
        reference = expected[key]
        rank_difference = rank_sum[key] - reference
        rank_absolute = rank_difference < 0 ? -rank_difference : rank_difference
        rank_squared_error += rank_difference * rank_difference
        if (rank_absolute > rank_max_error) rank_max_error = rank_absolute
        if ((rank_sum[key] > 0.3) != reference) rank_support_mismatch++

        expected_score = reference ? score[key] : 0
        scored_difference = scored_sum[key] - expected_score
        scored_absolute = scored_difference < 0 ? -scored_difference : scored_difference
        scored_squared_error += scored_difference * scored_difference
        if (scored_absolute > scored_max_error) scored_max_error = scored_absolute
        if ((scored_sum[key] > 0.3) != reference) scored_support_mismatch++

        if (dominant_rows[key] != reference) dominant_violations++
        if (second_largest[key] > 0.3) secondary_rows++
        if (second_largest[key] > max_secondary)
          max_secondary = second_largest[key]
        count++
      }
      printf "%-10s rank   support_mismatch=%d dominant_violations=%d " \
             "secondary_gt_0.3=%d max_secondary=%.5e RMSE=%.5e max_abs=%.5e\n", \
             implementation, rank_support_mismatch + 0, \
             dominant_violations + 0, secondary_rows + 0, max_secondary, \
             sqrt(rank_squared_error / count), rank_max_error
      printf "%-10s scored support_mismatch=%d RMSE=%.5e max_abs=%.5e\n", \
             implementation, scored_support_mismatch + 0, \
             sqrt(scored_squared_error / count), scored_max_error
    }
  ' "$implementation_gate" "$rank_block_0" "$rank_block_1" \
    "$scored_block_0" "$scored_block_1"
}

compare_aggregated_masks() {
  local label=$1
  local original_block_0="$2"
  local original_block_1="$3"
  local cheddar_block_0="$4"
  local cheddar_block_1="$5"
  require_file "$original_block_0"
  require_file "$original_block_1"
  require_file "$cheddar_block_0"
  require_file "$cheddar_block_1"

  awk -F, -v label="$label" '
    $1 !~ /^#/ && $1 != "slot" {
      if (FILENAME == ARGV[1] || FILENAME == ARGV[2]) {
        block = FILENAME == ARGV[1] ? 0 : 1
        key = $3 SUBSEP (block * 64 + $5)
        original[key] += $6 + 0
        original_seen[key] = 1
      } else {
        block = FILENAME == ARGV[3] ? 0 : 1
        key = $3 SUBSEP (block * 64 + $5)
        cheddar[key] += $6 + 0
        cheddar_seen[key] = 1
      }
    }
    END {
      for (key in original_seen) {
        if (!(key in cheddar_seen)) {
          missing_cheddar++
          continue
        }
        difference = cheddar[key] - original[key]
        absolute = difference < 0 ? -difference : difference
        squared_error += difference * difference
        if (absolute > max_error) max_error = absolute
        if ((cheddar[key] > 0.3) != (original[key] > 0.3))
          decision_mismatch++
        count++
      }
      for (key in cheddar_seen)
        if (!(key in original_seen)) missing_original++
      if (!count || missing_original || missing_cheddar) {
        printf "Comparison %s has count/mapping errors: compared=%d " \
               "missing_original=%d missing_cheddar=%d\n", \
               label, count, missing_original, missing_cheddar > "/dev/stderr"
        exit 1
      }
      printf "%-25s %-19s %7d %12.5e %12.5e %10d\n", \
             label, "expert_token", count, sqrt(squared_error / count), \
             max_error, decision_mismatch + 0
    }
  ' "$original_block_0" "$original_block_1" \
    "$cheddar_block_0" "$cheddar_block_1"
}

compare_slots "stage1_score" stage1_row - \
  0051_BatchRanking_MultiCT_score_ct_0.csv \
  0000_Stage1_score.csv
compare_slots "stage1_comparison" stage1_real_pairs 0.5 \
  0056_BatchRanking_MultiCT_cmp_ct_pair_0_0_shift_0.csv \
  0006_Stage1_comparisons.csv
compare_slots "stage1_loss_count" stage1_row - \
  0057_BatchRanking_MultiCT_aggregated_losses_ct_0.csv \
  0007_Stage1_aggregated_losses.csv
compare_slots "stage1_topk_mask" stage1_row 0.3 \
  0064_BatchRanking_MultiCT_topk_mask_ct_0.csv \
  0014_Stage1_topk_mask.csv
compare_slots "stage1_selected_score" stage1_row - \
  0065_MultiCT_selected_scores_ct_0.csv \
  0016_Stage1_selected_scores.csv
compare_slots "stage2_block_score_0" stage2_row - \
  0068_MultiCT_block_scores_ct_0.csv \
  0017_Transform_block_scores_0.csv
compare_slots "stage2_block_score_1" stage2_row - \
  0069_MultiCT_block_scores_ct_1.csv \
  0018_Transform_block_scores_1.csv
compare_stage2_pairs "stage2_comparison_0_0" 0 0 \
  0076_LayerRanking_MultiCT_cmp_ct_pair_0_0_shift_0.csv \
  0028_Stage2_comparisons_0_0.csv
compare_stage2_pairs "stage2_comparison_0_1" 0 1 \
  0079_LayerRanking_MultiCT_cmp_ct_pair_0_1_shift_0.csv \
  0040_Stage2_comparisons_0_1.csv
compare_stage2_pairs "stage2_comparison_1_1" 1 1 \
  0082_LayerRanking_MultiCT_cmp_ct_pair_1_1_shift_0.csv \
  0034_Stage2_comparisons_1_1.csv
compare_selected_win_counts "stage2_win_count_0" 0 \
  0085_LayerRanking_MultiCT_win_count_ct_0.csv \
  0042_Stage2_win_count_0.csv
compare_selected_win_counts "stage2_win_count_1" 1 \
  0100_LayerRanking_MultiCT_win_count_ct_1.csv \
  0044_Stage2_win_count_1.csv
compare_slots "expanded_score_0" all - \
  0113_MultiCT_expanded_scores_0.csv \
  0057_Final_expanded_scores_0.csv
compare_slots "expanded_score_1" all - \
  0115_MultiCT_expanded_scores_1.csv \
  0071_Final_expanded_scores_1.csv

awk -F, '
  NR == FNR {
    if (FNR > 1) {
      key = $1 SUBSEP $2
      score[key] = $3 + 0
      expected[key] = $5 + 0
    }
    next
  }
  FNR > 1 {
    key = $1 SUBSEP $2
    difference = ($3 + 0) - score[key]
    absolute = difference < 0 ? -difference : difference
    squared_error += difference * difference
    if (absolute > max_error) max_error = absolute
    if (($4 + 0) != expected[key]) decision_mismatch++
    count++
  }
  END {
    printf "%-25s %-19s %7d %12.5e %12.5e %10d\n", \
           "plaintext_gate_score", "expert_token", count, \
           sqrt(squared_error / count), max_error, decision_mismatch + 0
  }
' "$original_gate" "$cheddar_gate"

awk -F, '
  NR == FNR {
    if (FNR > 1) {
      key = $1 SUBSEP $2
      value[key] = $5 + 0
      expected[key] = $6 + 0
    }
    next
  }
  FNR > 1 {
    key = $1 SUBSEP $2
    difference = ($5 + 0) - value[key]
    absolute = difference < 0 ? -difference : difference
    squared_error += difference * difference
    if (absolute > max_error) max_error = absolute
    if ((($5 + 0) > 0.3) != (value[key] > 0.3)) decision_mismatch++
    if (($6 + 0) != expected[key]) expected_mismatch++
    count++
  }
  END {
    printf "%-25s %-19s %7d %12.5e %12.5e %10d\n", \
           "final_combined_mask", "expert_token", count, \
           sqrt(squared_error / count), max_error, decision_mismatch + 0
    if (expected_mismatch) {
      printf "Plaintext-reference mismatch between runs: %d\n", \
             expected_mismatch > "/dev/stderr"
      exit 1
    }
  }
' "$original_final" "$cheddar_final"

compare_aggregated_masks "rank_mask_aggregate" \
  "$original_dir/0117_MultiCT_final_rank_mask_0_0.csv" \
  "$original_dir/0118_MultiCT_final_rank_mask_1_0.csv" \
  "$cheddar_dir/0056_RankIndicator_rank_mask_0.csv" \
  "$cheddar_dir/0070_RankIndicator_rank_mask_1.csv"
compare_aggregated_masks "scored_mask_aggregate" \
  "$original_dir/0114_MultiCT_scored_mask_0_0.csv" \
  "$original_dir/0116_MultiCT_scored_mask_1_0.csv" \
  "$cheddar_dir/0058_Final_scored_mask_0.csv" \
  "$cheddar_dir/0072_Final_scored_mask_1.csv"

echo
echo "Output semantics (aggregated over all rank rows)"
implementation_gate=$original_gate
summarize_output original 5 \
  "$original_dir/0117_MultiCT_final_rank_mask_0_0.csv" \
  "$original_dir/0118_MultiCT_final_rank_mask_1_0.csv" \
  "$original_dir/0114_MultiCT_scored_mask_0_0.csv" \
  "$original_dir/0116_MultiCT_scored_mask_1_0.csv"
implementation_gate=$cheddar_gate
summarize_output cheddar 4 \
  "$cheddar_dir/0056_RankIndicator_rank_mask_0.csv" \
  "$cheddar_dir/0070_RankIndicator_rank_mask_1.csv" \
  "$cheddar_dir/0058_Final_scored_mask_0.csv" \
  "$cheddar_dir/0072_Final_scored_mask_1.csv"
