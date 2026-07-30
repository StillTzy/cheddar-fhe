#!/usr/bin/env python3
"""Summarize routing-frontend verification, levels, and timings from logs."""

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
        fields = {name: scalar(value) for name, value in FIELD.findall(body)}
        records.append(
            {
                "line": line_number,
                "category": category,
                "body": body,
                "fields": fields,
            }
        )
    return records


def latest(records, category, contains=""):
    matches = [
        record
        for record in records
        if record["category"] == category and contains in record["body"]
    ]
    return matches[-1] if matches else None


def summarize(path):
    records = parse(path)
    timing = latest(records, "Timing")
    operations = latest(records, "Operations")
    result = latest(records, "Result")
    repeated = latest(records, "Verification", "repeated_evaluate")
    gate = latest(records, "Verification", "gate active=")
    softmax = latest(records, "Verification", "softmax_values active=")
    sums = latest(records, "Verification", "softmax_sum_max_abs=")
    raw_cube = latest(records, "Verification", "raw_cube")
    ready_cube = latest(records, "Verification", "ready_cube")
    metadata = [record for record in records if record["category"] == "Metadata"]
    return {
        "path": str(path),
        "result": result["body"] if result else "MISSING",
        "repeated_evaluate": repeated["fields"] if repeated else {},
        "gate": gate["fields"] if gate else {},
        "softmax": softmax["fields"] if softmax else {},
        "softmax_sums": sums["fields"] if sums else {},
        "raw_cube": raw_cube["fields"] if raw_cube else {},
        "ready_cube": ready_cube["fields"] if ready_cube else {},
        "metadata": [record["body"] for record in metadata],
        "timing_ms": timing["fields"] if timing else {},
        "operations": operations["fields"] if operations else {},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", type=Path)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    summaries = [summarize(path) for path in args.logs]
    if args.json:
        print(json.dumps(summaries, indent=2, sort_keys=True))
        return
    for summary in summaries:
        timing = summary["timing_ms"]
        print(summary["path"])
        print(f"  result: {summary['result']}")
        print(
            "  max errors: "
            f"gate={summary['gate'].get('max_abs', 'NA')} "
            f"softmax={summary['softmax'].get('max_abs', 'NA')} "
            f"sum={summary['softmax_sums'].get('softmax_sum_max_abs', 'NA')} "
            f"raw_cube={summary['raw_cube'].get('max_abs', 'NA')} "
            f"ready_cube={summary['ready_cube'].get('max_abs', 'NA')}"
        )
        print(
            "  compute ms: "
            f"gate={timing.get('gate_matmul_ms', 'NA')} "
            f"softmax={timing.get('softmax_total_ms', 'NA')} "
            f"frontend={timing.get('frontend_total_ms', 'NA')}"
        )


if __name__ == "__main__":
    main()
