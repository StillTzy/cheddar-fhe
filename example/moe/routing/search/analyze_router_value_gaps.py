#!/usr/bin/env python3

"""Find the smallest expert-score gaps in captured router traces."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


SPLIT_NAMES = ("calibration", "validation", "test")


@dataclass
class Minimum:
    value: float = math.inf
    context: dict[str, Any] | None = None


@dataclass
class GapMetric:
    comparisons: int = 0
    ties: int = 0
    minimum: Minimum = None  # type: ignore[assignment]
    minimum_positive: Minimum = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        self.minimum = Minimum()
        self.minimum_positive = Minimum()


def _context(
    row: np.ndarray,
    sorted_indices: np.ndarray,
    lower_index: int,
    upper_index: int,
    group: int,
    layer: int,
    token: int,
    trace: Any,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    lower_expert = int(sorted_indices[lower_index])
    upper_expert = int(sorted_indices[upper_index])
    sample_ordinal = int(trace["sample_ordinal"][group, token])
    samples = metadata.get("samples", [])
    sample_id = None
    if 0 <= sample_ordinal < len(samples):
        sample_id = samples[sample_ordinal].get("sample_id")
    dataset_index = int(trace["dataset_index"][group])
    dataset_names = metadata.get("dataset_names", [])
    dataset = (
        dataset_names[dataset_index]
        if 0 <= dataset_index < len(dataset_names)
        else str(dataset_index)
    )
    split_index = int(trace["split_index"][group])
    split = (
        SPLIT_NAMES[split_index]
        if 0 <= split_index < len(SPLIT_NAMES)
        else str(split_index)
    )
    lower_value = float(row[lower_expert])
    upper_value = float(row[upper_expert])
    return {
        "gap": upper_value - lower_value,
        "lower_value": lower_value,
        "upper_value": upper_value,
        "lower_expert": lower_expert,
        "upper_expert": upper_expert,
        "group_index": group,
        "split": split,
        "dataset": dataset,
        "layer": layer,
        "group_token_index": token,
        "sample_ordinal": sample_ordinal,
        "sample_id": sample_id,
        "token_position": int(trace["token_position"][group, token]),
    }


def _update(
    metric: GapMetric,
    gaps: np.ndarray,
    rows: np.ndarray,
    row_groups: np.ndarray,
    row_layers: np.ndarray,
    row_tokens: np.ndarray,
    sorted_lower_indices: np.ndarray,
    group_begin: int,
    trace: Any,
    metadata: dict[str, Any],
) -> None:
    if gaps.ndim == 1:
        gaps = gaps[:, None]
        sorted_lower_indices = sorted_lower_indices[:, None]
    metric.comparisons += int(gaps.size)
    metric.ties += int(np.count_nonzero(gaps == 0.0))

    def record(target: Minimum, candidates: np.ndarray) -> None:
        flat = int(np.argmin(candidates))
        value = float(candidates.flat[flat])
        if not math.isfinite(value) or value >= target.value:
            return
        row_index, gap_index = np.unravel_index(flat, candidates.shape)
        lower_index = int(sorted_lower_indices[row_index, gap_index])
        sorted_indices = np.argsort(rows[row_index], kind="stable")
        target.value = value
        target.context = _context(
            rows[row_index],
            sorted_indices,
            lower_index,
            lower_index + 1,
            group_begin + int(row_groups[row_index]),
            int(row_layers[row_index]),
            int(row_tokens[row_index]),
            trace,
            metadata,
        )

    record(metric.minimum, gaps)
    record(metric.minimum_positive, np.where(gaps > 0.0, gaps, np.inf))


def _analyze_stage(
    trace: Any,
    array_name: str,
    metadata: dict[str, Any],
    top_k: int,
    chunk_groups: int,
) -> dict[str, Any]:
    values = trace[array_name]
    valid_mask = trace["valid_mask"]
    if values.ndim != 4:
        raise ValueError(f"{array_name} must have [group, layer, expert, token]")
    groups, layers, experts, tokens = values.shape
    if valid_mask.shape != (groups, tokens):
        raise ValueError("valid_mask does not match router trace dimensions")
    if not 1 < top_k < experts:
        raise ValueError("top_k must leave at least one unselected expert")

    metrics = {
        "all_expert_adjacent": GapMetric(),
        "topk_selected_adjacent": GapMetric(),
        "topk_selection_boundary": GapMetric(),
        "topk_selected_span": GapMetric(),
    }
    valid_rows = 0
    for begin in range(0, groups, chunk_groups):
        end = min(begin + chunk_groups, groups)
        chunk = np.asarray(values[begin:end])
        finite = np.isfinite(chunk)
        if not np.all(finite):
            raise ValueError(f"{array_name} contains non-finite values")
        mask = np.broadcast_to(
            valid_mask[begin:end, None, :], (end - begin, layers, tokens)
        )
        row_groups, row_layers, row_tokens = np.nonzero(mask)
        rows = chunk.transpose(0, 1, 3, 2)[mask]
        valid_rows += rows.shape[0]
        sorted_values = np.sort(rows, axis=1, kind="stable")
        adjacent = np.diff(sorted_values, axis=1)
        all_lower = np.broadcast_to(
            np.arange(experts - 1, dtype=np.int32), adjacent.shape
        )
        _update(
            metrics["all_expert_adjacent"],
            adjacent,
            rows,
            row_groups,
            row_layers,
            row_tokens,
            all_lower,
            begin,
            trace,
            metadata,
        )

        selected_begin = experts - top_k
        selected_gaps = adjacent[:, selected_begin:]
        selected_lower = np.broadcast_to(
            np.arange(selected_begin, experts - 1, dtype=np.int32),
            selected_gaps.shape,
        )
        _update(
            metrics["topk_selected_adjacent"],
            selected_gaps,
            rows,
            row_groups,
            row_layers,
            row_tokens,
            selected_lower,
            begin,
            trace,
            metadata,
        )

        boundary_index = selected_begin - 1
        _update(
            metrics["topk_selection_boundary"],
            adjacent[:, boundary_index],
            rows,
            row_groups,
            row_layers,
            row_tokens,
            np.full(rows.shape[0], boundary_index, dtype=np.int32),
            begin,
            trace,
            metadata,
        )

        span = sorted_values[:, -1] - sorted_values[:, selected_begin]
        # A span is not adjacent. Retain the same context schema with the Kth
        # selected expert as the lower endpoint and the top-1 expert as upper.
        span_metric = metrics["topk_selected_span"]
        span_metric.comparisons += int(span.size)
        span_metric.ties += int(np.count_nonzero(span == 0.0))
        for target, candidates in (
            (span_metric.minimum, span),
            (span_metric.minimum_positive, np.where(span > 0.0, span, np.inf)),
        ):
            row_index = int(np.argmin(candidates))
            value = float(candidates[row_index])
            if not math.isfinite(value) or value >= target.value:
                continue
            sorted_indices = np.argsort(rows[row_index], kind="stable")
            context = _context(
                rows[row_index],
                sorted_indices,
                selected_begin,
                experts - 1,
                begin + int(row_groups[row_index]),
                int(row_layers[row_index]),
                int(row_tokens[row_index]),
                trace,
                metadata,
            )
            context["gap"] = value
            target.value = value
            target.context = context

    result: dict[str, Any] = {
        "shape": list(values.shape),
        "valid_token_layer_rows": valid_rows,
        "metrics": {},
    }
    for name, metric in metrics.items():
        result["metrics"][name] = {
            "comparison_count": metric.comparisons,
            "tie_count": metric.ties,
            "minimum_including_ties": metric.minimum.value,
            "minimum_including_ties_context": metric.minimum.context,
            "minimum_strictly_positive": metric.minimum_positive.value,
            "minimum_strictly_positive_context": metric.minimum_positive.context,
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("trace_dir", type=Path)
    parser.add_argument("--chunk-groups", type=int, default=8)
    args = parser.parse_args()
    if args.chunk_groups <= 0:
        raise ValueError("chunk-groups must be positive")

    metadata_path = args.trace_dir / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    trace_path = args.trace_dir / metadata.get("trace_file", "router_traces.npz")
    top_k = int(metadata["top_k"])
    with np.load(trace_path, allow_pickle=False) as trace:
        result = {
            "provenance": {
                "model_name": metadata.get("model_name"),
                "checkpoint_revision": metadata.get("checkpoint_revision"),
                "trace_sha256": metadata.get("trace_sha256"),
                "schema_version": metadata.get("schema_version"),
                "score_stage": metadata.get("score_stage"),
                "extraction_dtype": metadata.get("extraction_dtype"),
                "softmax_dtype": metadata.get("softmax_dtype"),
                "group_size": metadata.get("group_size"),
                "group_counts": metadata.get("group_counts"),
                "sample_count": metadata.get("sample_count"),
                "num_layers": metadata.get("num_layers"),
                "num_experts": metadata.get("num_experts"),
                "top_k": top_k,
                "incomplete_group_policy": metadata.get(
                    "incomplete_group_policy"
                ),
            },
            "stages": {},
        }
        for array_name in ("logits_pre_softmax", "scores_post_softmax"):
            result["stages"][array_name] = _analyze_stage(
                trace, array_name, metadata, top_k, args.chunk_groups
            )
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
