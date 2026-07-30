#!/usr/bin/env python3

import argparse
import csv
import math
from pathlib import Path


def read_logical(path: Path) -> dict[tuple[int, int], float]:
    values: dict[tuple[int, int], float] = {}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            values[(int(row["token"]), int(row["dim"]))] = float(row["value"])
    return values


def compare(actual: dict[tuple[int, int], float],
            expected: dict[tuple[int, int], float]) -> tuple[float, float, float, int]:
    if actual.keys() != expected.keys():
        missing = len(expected.keys() - actual.keys())
        extra = len(actual.keys() - expected.keys())
        raise ValueError(f"logical coordinate mismatch: missing={missing}, extra={extra}")
    squared = 0.0
    absolute = 0.0
    maximum = 0.0
    nonfinite = 0
    for coordinate, reference in expected.items():
        value = actual[coordinate]
        if not math.isfinite(value):
            nonfinite += 1
            continue
        error = abs(value - reference)
        squared += error * error
        absolute += error
        maximum = max(maximum, error)
    count = len(expected)
    return math.sqrt(squared / count), absolute / count, maximum, nonfinite


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Compare Cheddar Combine debug logical outputs")
    parser.add_argument("debug_dir", type=Path)
    args = parser.parse_args()
    root = args.debug_dir
    manifest = root / "manifest.csv"
    if not manifest.is_file():
        raise FileNotFoundError(f"missing manifest: {manifest}")

    references = {
        "rotacc_logical_output.csv": "sparse_expected.csv",
        "naive_logical_output.csv": "sparse_expected.csv",
        "ccmm_logical_output.csv": "sparse_expected.csv",
        "dense_logical_output.csv": "dense_expected.csv",
    }
    compared = 0
    for actual_name, expected_name in references.items():
        actual_path = root / actual_name
        if not actual_path.is_file():
            continue
        expected_path = root / expected_name
        if not expected_path.is_file():
            raise FileNotFoundError(f"missing reference: {expected_path}")
        stats = compare(read_logical(actual_path), read_logical(expected_path))
        print(
            f"{actual_name}: RMSE={stats[0]:.12e} "
            f"mean_abs_error={stats[1]:.12e} "
            f"max_abs_error={stats[2]:.12e} nonfinite={stats[3]}"
        )
        compared += 1
    if compared == 0:
        raise FileNotFoundError(f"no Combine logical output CSV found in {root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
