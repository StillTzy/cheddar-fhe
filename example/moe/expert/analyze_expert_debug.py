#!/usr/bin/env python3
"""Summarize Expert or Dispatch-to-Expert-to-Combine benchmark logs."""

import argparse
import json
import math
import re
from pathlib import Path


RECORD = re.compile(r"^\[([^]]+)\]\s*(.*)$")
FIELD = re.compile(r"([A-Za-z0-9_]+)=([^\s]+)")


def scalar(value):
    if value in {"PASS", "FAIL", "YES", "NO"}:
        return value
    try:
        parsed = float(value)
        return parsed if math.isfinite(parsed) else value
    except ValueError:
        return value


def parse(path):
    records = []
    for line_number, line in enumerate(path.read_text(errors="replace").splitlines(), 1):
        match = RECORD.match(line)
        if not match:
            continue
        category, body = match.groups()
        records.append(
            {
                "line": line_number,
                "category": category,
                "body": body,
                "fields": {
                    name: scalar(value) for name, value in FIELD.findall(body)
                },
            }
        )
    return records


def summarize(path):
    records = parse(path)
    verifications = [
        record for record in records if record["category"] == "Verification"
    ]
    timings = [record for record in records if record["category"] == "Timing"]
    summaries = [record for record in records if record["category"] == "Summary"]
    results = [record for record in records if record["category"] == "Result"]
    preparation = [
        record for record in records if record["category"] == "Preparation"
    ]
    return {
        "path": str(path),
        "result": results[-1]["body"] if results else "MISSING",
        "verification": [record["body"] for record in verifications],
        "timing_samples": [record["fields"] for record in timings],
        "summaries": [record["body"] for record in summaries],
        "stage_preparation": [record["body"] for record in preparation],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", type=Path)
    parser.add_argument("--source-core-ms", type=float)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    output = [summarize(path) for path in args.logs]
    if args.source_core_ms is not None:
        for summary in output:
            samples = summary["timing_samples"]
            if not samples:
                continue
            core = samples[-1].get("core_ms")
            if core is None:
                core = samples[-1].get("compute_excluding_prepare_ms")
            if isinstance(core, float):
                summary["source_core_ms"] = args.source_core_ms
                summary["core_ratio"] = core / args.source_core_ms
    if args.json:
        print(json.dumps(output, indent=2, sort_keys=True))
        return
    for summary in output:
        print(summary["path"])
        print(f"  result: {summary['result']}")
        for verification in summary["verification"]:
            print(f"  verification: {verification}")
        for timing in summary["timing_samples"]:
            core = timing.get("core_ms", timing.get("compute_excluding_prepare_ms", "NA"))
            prepare = sum(
                value
                for name, value in timing.items()
                if name.endswith("_prepare_ms") and isinstance(value, float)
            )
            if "expert_prepare_only_ms" in timing:
                prepare = timing["expert_prepare_only_ms"]
            print(f"  timing: core_ms={core} prepare_ms={prepare}")
        if "core_ratio" in summary:
            print(f"  source core ratio: {summary['core_ratio']:.4f}x")


if __name__ == "__main__":
    main()
