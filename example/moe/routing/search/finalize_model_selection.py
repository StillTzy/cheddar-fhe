#!/usr/bin/env python3

"""Select a model-validated CMP allocation and emit its Cheddar config."""

from __future__ import annotations

import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np

import run_cmp_precision_search as search


ALLOCATION_FIELDS = (
    "et_pair_candidate",
    "et_topk_candidate",
    "gt_pair_candidate",
    "gt_indicator_candidate",
)
SITE_FIELDS = {
    "et_pair": "et_pair_candidate",
    "et_topk": "et_topk_candidate",
    "gt_pair": "gt_pair_candidate",
    "gt_indicator": "gt_indicator_candidate",
}
CHEDDAR_BOOT_END_LEVEL = 10
CHEDDAR_SITE_INPUT_LEVELS = {
    "et_pair": 9,
    "et_topk": 10,
    "gt_pair": 8,
    "gt_indicator": 9,
}
CHEDDAR_SITE_MINIMUM_OUTPUT_LEVELS = {
    "et_pair": 3,
    "et_topk": 2,
    "gt_pair": 2,
    # Preserve rank-mask L4+/scored-mask L3+ compatibility with Dispatch and
    # Combine after the two final mask multiplications.
    "gt_indicator": 5,
}
QWEN_PROXY_CMP_CALLS = {
    "et_pair": 10,
    "et_topk": 4,
    "gt_pair": 20,
    "gt_indicator": 8,
}


def _csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def _allocation(path: Path) -> dict[str, str]:
    payload = json.loads(path.read_text(encoding="ascii"))
    return {field: str(payload[field]) for field in ALLOCATION_FIELDS}


def _dominates(left: dict[str, object], right: dict[str, object]) -> bool:
    no_worse = (
        float(left["macro_accuracy"]) >= float(right["macro_accuracy"])
        and float(left["cheddar_bootstrap_ops"])
        <= float(right["cheddar_bootstrap_ops"])
        and float(left["estimated_ct_ct_multiplication_ops"])
        <= float(right["estimated_ct_ct_multiplication_ops"])
    )
    strict = (
        float(left["macro_accuracy"]) > float(right["macro_accuracy"])
        or float(left["cheddar_bootstrap_ops"])
        < float(right["cheddar_bootstrap_ops"])
        or float(left["estimated_ct_ct_multiplication_ops"])
        < float(right["estimated_ct_ct_multiplication_ops"])
    )
    return no_worse and strict


def _output_level(
    site: str, stages: list[dict[str, object]], bootstraps: list[int]
) -> int | None:
    level = CHEDDAR_SITE_INPUT_LEVELS[site]
    for index, stage in enumerate(stages):
        depth = int(stage["depth"])
        if level < depth:
            return None
        level -= depth
        if index in bootstraps:
            level = CHEDDAR_BOOT_END_LEVEL
    return level


def _deployment_bootstraps(
    site: str, stages: list[dict[str, object]], bootstraps: list[int]
) -> list[int]:
    minimum_output = CHEDDAR_SITE_MINIMUM_OUTPUT_LEVELS[site]
    output_level = _output_level(site, stages, bootstraps)
    if output_level is not None and output_level >= minimum_output:
        return bootstraps

    available = [
        index
        for index in range(len(stages) - 1)
        if index not in bootstraps
    ]
    for added_count in range(1, len(available) + 1):
        feasible = []
        for added in itertools.combinations(available, added_count):
            placement = sorted([*bootstraps, *added])
            output_level = _output_level(site, stages, placement)
            if output_level is not None and output_level >= minimum_output:
                feasible.append((placement, output_level))
        if feasible:
            # Prefer the highest retained output level, then a later boot.
            return max(feasible, key=lambda item: (item[1], item[0]))[0]
    raise RuntimeError(f"cannot place enough bootstraps for Cheddar site {site}")


def _cheddar_config(
    allocation: dict[str, str], catalog: dict[str, dict[str, str]]
) -> dict[str, object]:
    sites = {}
    for site, field in SITE_FIELDS.items():
        row = catalog[allocation[field]]
        degrees = [int(value) for value in row["degrees"].split("->")]
        scales = [float(value) for value in json.loads(row["stage_cheb_scales"])]
        canonical_coefficients = [
            np.asarray(stage, dtype=np.float64)
            for stage in json.loads(row["stage_coefficients"])
        ]
        stages = []
        for index, (degree, coefficients) in enumerate(
            zip(degrees, canonical_coefficients)
        ):
            output_scale = 0.5 if index + 1 == len(degrees) else 1.0 / scales[index + 1]
            stages.append(
                {
                    "degree": degree,
                    "depth": search.DEGREE_COST[degree][0],
                    "coefficients": [
                        float(value) for value in coefficients * output_scale
                    ],
                }
            )
        placement = row["bootstrap_placement"]
        bootstraps = (
            []
            if placement == "none"
            else [
                int(value.removeprefix("after_stage_"))
                for value in placement.split(";")
            ]
        )
        bootstraps = _deployment_bootstraps(site, stages, bootstraps)
        comparison_error = float(row["max_comparison_error_on_domain"])
        sites[site] = {
            "candidate_id": allocation[field],
            "epsilon": float(row["epsilon"]),
            "eta": float(row["eta"]),
            "stages": stages,
            "bootstrap_after_stages": bootstraps,
            "plain_validation_tolerance": min(0.49, max(5e-3, 1.25 * comparison_error)),
        }
    return {
        "schema_version": 1,
        "parameter_profile": "bootparam_40_64bit",
        "boot_end_level": CHEDDAR_BOOT_END_LEVEL,
        "coefficient_basis": (
            "normalized standard Chebyshev T_j(x); each non-final output is "
            "divided by the next stage domain scale and final 0.5 is absorbed"
        ),
        "sites": sites,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-accuracy-dir", type=Path, required=True)
    parser.add_argument("--validation-csv", type=Path, required=True)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--allocation", type=Path, action="append", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    accuracy_rows = _csv(args.model_accuracy_dir / "model_accuracy.csv")
    model_metadata = json.loads(
        (args.model_accuracy_dir / "model_accuracy_metadata.json").read_text(
            encoding="ascii"
        )
    )
    validation_rows = _csv(args.validation_csv)
    catalog = {row["candidate_id"]: row for row in _csv(args.catalog)}
    exact_accuracy = next(
        float(row["accuracy"])
        for row in accuracy_rows
        if row["mode"] == "exact" and row["dataset"] == "macro_average"
    )

    candidates = []
    allocations: dict[str, dict[str, str]] = {}
    cheddar_configs: dict[str, dict[str, object]] = {}
    for path in args.allocation:
        label = path.stem
        allocation = _allocation(path)
        allocations[label] = allocation
        cheddar_config = _cheddar_config(allocation, catalog)
        cheddar_configs[label] = cheddar_config
        cheddar_bootstrap_ops = sum(
            QWEN_PROXY_CMP_CALLS[site]
            * len(site_config["bootstrap_after_stages"])
            for site, site_config in cheddar_config["sites"].items()
        )
        mode = f"polynomial:{label}"
        macro_accuracy = next(
            float(row["accuracy"])
            for row in accuracy_rows
            if row["mode"] == mode and row["dataset"] == "macro_average"
        )
        routing = next(
            row
            for row in validation_rows
            if all(row[field] == allocation[field] for field in ALLOCATION_FIELDS)
        )
        comparison = model_metadata["allocation_comparisons"][mode]
        diagnostics = model_metadata["routing_diagnostics"][mode]
        valid = (
            float(routing["stage_range_escape_count"]) == 0.0
            and float(routing["nonfinite_count"]) == 0.0
            and float(diagnostics["stage_range_escape_count"]) == 0.0
            and float(diagnostics["nonfinite_count"]) == 0.0
        )
        candidates.append(
            {
                "allocation": label,
                **allocation,
                "valid": valid,
                "macro_accuracy": macro_accuracy,
                "exact_balanced_macro_accuracy": exact_accuracy,
                "additional_accuracy_drop": exact_accuracy - macro_accuracy,
                "exact_prediction_agreement": float(
                    comparison["exact_prediction_agreement"]
                ),
                "mean_choice_logit_rmse": float(comparison["mean_choice_logit_rmse"]),
                "estimated_bootstrap_ops": int(
                    float(routing["estimated_bootstrap_ops"])
                ),
                "cheddar_bootstrap_ops": cheddar_bootstrap_ops,
                "estimated_ct_ct_multiplication_ops": int(
                    float(routing["estimated_ct_ct_multiplication_ops"])
                ),
                "support_loss": int(float(routing["support_loss"])),
                "rank_row_mismatch": int(float(routing["rank_row_mismatch"])),
                "model_stage_range_escape_count": int(
                    float(diagnostics["stage_range_escape_count"])
                ),
                "model_nonfinite_count": int(float(diagnostics["nonfinite_count"])),
            }
        )

    valid = [row for row in candidates if bool(row["valid"])]
    if not valid:
        raise RuntimeError("no range-safe model allocation is available")
    pareto = [
        row
        for row in valid
        if not any(_dominates(other, row) for other in valid if other is not row)
    ]
    selected = min(
        valid,
        key=lambda row: (
            -float(row["macro_accuracy"]),
            float(row["cheddar_bootstrap_ops"]),
            float(row["estimated_ct_ct_multiplication_ops"]),
            float(row["mean_choice_logit_rmse"]),
        ),
    )
    selected_allocation = allocations[str(selected["allocation"])]
    result = {
        "selection_split": "validation",
        "held_out_test_read": False,
        "balanced_reference": "exact Top-K/Top-U routing with G=128 and U=17",
        "selection_policy": (
            "range-safe maximum macro accuracy, then minimum Cheddar bootstrap "
            "operations, CT-CT multiplications, and choice-logit RMSE"
        ),
        "selected": selected,
        "model_pareto": pareto,
        "all_allocations": candidates,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    config_dir = args.output_dir / "cheddar_model_configs"
    config_dir.mkdir(parents=True, exist_ok=True)
    for label, cheddar_config in cheddar_configs.items():
        (config_dir / f"{label}.json").write_text(
            json.dumps(cheddar_config, indent=2, sort_keys=True) + "\n",
            encoding="ascii",
        )
    (args.output_dir / "model_selection.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="ascii"
    )
    (args.output_dir / "model_selected_allocation.json").write_text(
        json.dumps(
            {
                **selected_allocation,
                "selection_split": "validation",
                "held_out_test_read": False,
                "selection_policy": result["selection_policy"],
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="ascii",
    )
    (args.output_dir / "cheddar_cmp_config_model_selected.json").write_text(
        json.dumps(
            cheddar_configs[str(selected["allocation"])], indent=2, sort_keys=True
        )
        + "\n",
        encoding="ascii",
    )
    print(json.dumps({"selected": selected, "pareto_count": len(pareto)}, indent=2))


if __name__ == "__main__":
    main()
