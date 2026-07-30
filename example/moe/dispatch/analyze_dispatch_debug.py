#!/usr/bin/env python3
"""Summarize one dispatch debug run or compare two runs by manifest label."""

import argparse
import csv
import math
import re
from pathlib import Path


def manifest_path(run: Path) -> Path:
    return run if run.name == "manifest.csv" else run / "manifest.csv"


def load_manifest(run: Path):
    path = manifest_path(run)
    if not path.is_file():
        raise FileNotFoundError(f"manifest not found: {path}")
    with path.open(newline="") as stream:
        entries = list(csv.DictReader(stream))
    return path.parent, {entry["label"]: entry for entry in entries}


def load_values(root: Path, entry):
    path = root / entry["file"]
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        fields = set(reader.fieldnames or [])
        values = {}
        for row in reader:
            if {"slot", "real", "imag"} <= fields:
                key = (int(row["slot"]),)
                value = complex(float(row["real"]), float(row["imag"]))
            elif {"token", "dimension", "value"} <= fields:
                key = (int(row["token"]), int(row["dimension"]))
                value = complex(float(row["value"]), 0.0)
            elif {"expert", "rank", "token"} <= fields:
                key = (int(row["expert"]), int(row["rank"]))
                value = complex(int(row["token"]), 0.0)
            else:
                raise ValueError(f"unsupported CSV schema in {path}")
            values[key] = value
    return values


def summarize(run: Path, label_pattern: re.Pattern):
    root, entries = load_manifest(run)
    print(f"manifest={root / 'manifest.csv'} entries={len(entries)}")
    print("label\tkind\tlevel\tscale\tmin\tmax\tnonzero/count")
    for label, entry in entries.items():
        if not label_pattern.search(label):
            continue
        print(
            f"{label}\t{entry['kind']}\t{entry['level']}\t{entry['scale']}\t"
            f"{entry['min']}\t{entry['max']}\t"
            f"{entry['nonzero_count']}/{entry['value_count']}"
        )


def compare(left: Path, right: Path, label_pattern: re.Pattern):
    left_root, left_entries = load_manifest(left)
    right_root, right_entries = load_manifest(right)
    selected_left = {label for label in left_entries if label_pattern.search(label)}
    selected_right = {label for label in right_entries if label_pattern.search(label)}
    common = sorted(selected_left & selected_right)
    missing_left = sorted(selected_right - selected_left)
    missing_right = sorted(selected_left - selected_right)
    print(
        f"left={left_root} right={right_root} common={len(common)} "
        f"missing_left={len(missing_left)} missing_right={len(missing_right)}"
    )
    for label in missing_left:
        print(f"MISSING_LEFT\t{label}")
    for label in missing_right:
        print(f"MISSING_RIGHT\t{label}")
    print("label\tvalues\trmse\tmax_abs\tkey_mismatch")
    structural_mismatch = bool(missing_left or missing_right)
    for label in common:
        left_values = load_values(left_root, left_entries[label])
        right_values = load_values(right_root, right_entries[label])
        shared_keys = left_values.keys() & right_values.keys()
        key_mismatch = len(left_values.keys() ^ right_values.keys())
        structural_mismatch |= key_mismatch != 0
        squared = 0.0
        maximum = 0.0
        for key in shared_keys:
            error = abs(left_values[key] - right_values[key])
            squared += error * error
            maximum = max(maximum, error)
        rmse = math.sqrt(squared / max(1, len(shared_keys)))
        print(
            f"{label}\t{len(shared_keys)}\t{rmse:.12e}\t"
            f"{maximum:.12e}\t{key_mismatch}"
        )
    return 1 if structural_mismatch else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("left", type=Path, help="debug directory or manifest.csv")
    parser.add_argument("right", type=Path, nargs="?", help="optional comparison run")
    parser.add_argument(
        "--label", default=".*", help="regular expression selecting manifest labels"
    )
    args = parser.parse_args()
    label_pattern = re.compile(args.label)
    if args.right is None:
        summarize(args.left, label_pattern)
        return 0
    return compare(args.left, args.right, label_pattern)


if __name__ == "__main__":
    raise SystemExit(main())
