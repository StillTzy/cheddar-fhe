#!/usr/bin/env python3

import argparse
import csv
import math
from pathlib import Path


SIGN_STAGES = (
    (
        0.0,
        0.63712222072011104,
        0.0,
        -0.21373050770622343,
        0.0,
        0.12992088044100075,
        0.0,
        -0.094708016108314697,
        0.0,
        0.075807895252696822,
        0.0,
        -0.064473590449679402,
        0.0,
        0.057419479623709704,
        0.0,
        -0.50337751500795336,
    ),
    (
        0.0,
        -0.017964682097208473,
        0.0,
        -0.99114325660534297,
        0.0,
        -0.53924265231637813,
        0.0,
        -0.72798241107724904,
        0.0,
        -0.44773975498456997,
        0.0,
        -0.51004155553611397,
        0.0,
        -0.28010118222491914,
        0.0,
        -0.51430314517548836,
    ),
    tuple(
        coefficient * 0.5
        for coefficient in (
            0.0,
            -0.27173330539907926,
            0.0,
            -1.8751305112335988,
            0.0,
            -1.0945169081104222,
            0.0,
            -1.2889262704459239,
            0.0,
            -0.82430232030671269,
            0.0,
            -0.78462915762178631,
            0.0,
            -0.46666191097869014,
            0.0,
            -0.38334335943014741,
            0.0,
            -0.19732584204806569,
            0.0,
            -0.14111661955834576,
            0.0,
            -0.057217784083670286,
            0.0,
            -0.035179355271244988,
            0.0,
            -0.008866367140959468,
            0.0,
            -0.0045420471720562472,
        )
    ),
)

STAGE2_BLOCKS = (
    (0, 0, "0028_Stage2_comparisons_0_0.csv"),
    (0, 1, "0040_Stage2_comparisons_0_1.csv"),
    (1, 1, "0034_Stage2_comparisons_1_1.csv"),
)


def read_debug_csv(path):
    with path.open(newline="") as stream:
        yield from csv.DictReader(line for line in stream if not line.startswith("#"))


def chebyshev_evaluate(value, coefficients):
    next_term = 0.0
    next_next_term = 0.0
    for coefficient in reversed(coefficients[1:]):
        term = 2.0 * value * next_term - next_next_term + coefficient
        next_next_term, next_term = next_term, term
    return value * next_term - next_next_term + coefficients[0]


def comparison_polynomial(value):
    for coefficients in SIGN_STAGES:
        value = chebyshev_evaluate(value, coefficients)
    return value + 0.5


class ErrorStats:
    def __init__(self):
        self.count = 0
        self.squared_error = 0.0
        self.max_error = 0.0
        self.decision_mismatch = 0

    def add(self, actual, expected):
        error = abs(actual - expected)
        self.count += 1
        self.squared_error += error * error
        self.max_error = max(self.max_error, error)
        self.decision_mismatch += (actual > 0.5) != (expected > 0.5)

    def merge(self, other):
        self.count += other.count
        self.squared_error += other.squared_error
        self.max_error = max(self.max_error, other.max_error)
        self.decision_mismatch += other.decision_mismatch

    def describe(self):
        if self.count == 0:
            raise RuntimeError("No meaningful Stage 2 comparisons found")
        rmse = math.sqrt(self.squared_error / self.count)
        return (
            f"n={self.count} RMSE={rmse:.6e} max={self.max_error:.6e} "
            f"decision_mismatch={self.decision_mismatch}"
        )


def load_inputs(original_directory, cheddar_directory):
    scores = {}
    for row in read_debug_csv(cheddar_directory / "gate_scores.csv"):
        scores[int(row["expert"]), int(row["token"])] = float(row["score"])

    topk = {}
    gate_path = original_directory / "gate_scores_matrix_128.csv"
    for row in read_debug_csv(gate_path):
        topk[int(row["expert"]), int(row["token"])] = bool(
            int(row["topk_selected"])
        )
    return scores, topk


def analyze_block(directory, scores, topk, left, right, filename):
    polynomial_stats = ErrorStats()
    hard_sign_stats = ErrorStats()
    for row in read_debug_csv(directory / filename):
        expert = int(row["layer"])
        row_index = int(row["row"])
        column_index = int(row["col"])
        left_token = left * 64 + column_index
        right_token = right * 64 + row_index
        if left == right and row_index == column_index:
            continue
        if not (topk[expert, left_token] or topk[expert, right_token]):
            continue

        left_score = scores[expert, left_token] if topk[expert, left_token] else 0.0
        right_score = (
            scores[expert, right_token] if topk[expert, right_token] else 0.0
        )
        difference = left_score - right_score
        actual = float(row["value"])
        polynomial_stats.add(actual, comparison_polynomial(difference))
        hard_sign_stats.add(actual, 1.0 if difference > 0.0 else 0.0)
    return polynomial_stats, hard_sign_stats


def main():
    parser = argparse.ArgumentParser(
        description="Separate Stage 2 CKKS error from composite-sign approximation error."
    )
    parser.add_argument("original_debug_dir", type=Path)
    parser.add_argument("cheddar_debug_dir", type=Path)
    args = parser.parse_args()

    scores, topk = load_inputs(args.original_debug_dir, args.cheddar_debug_dir)
    polynomial_total = ErrorStats()
    hard_sign_total = ErrorStats()
    for left, right, filename in STAGE2_BLOCKS:
        polynomial, hard_sign = analyze_block(
            args.cheddar_debug_dir, scores, topk, left, right, filename
        )
        polynomial_total.merge(polynomial)
        hard_sign_total.merge(hard_sign)

    print("versus plaintext polynomial:", polynomial_total.describe())
    print("versus hard sign:           ", hard_sign_total.describe())


if __name__ == "__main__":
    main()
