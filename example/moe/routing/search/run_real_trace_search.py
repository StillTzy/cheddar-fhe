#!/usr/bin/env python3

"""Run routing-aware CMP search on frozen real-model router traces."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import itertools
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

import run_cmp_precision_search as search
from trace_format import SPLIT_NAMES, TRACE_SCHEMA_VERSION


MODEL_REVISION = "1a758c50ecb6350748b9ce0a99d2352fd9fc11c9"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_trace(trace_dir: Path) -> tuple[dict[str, object], dict[str, np.ndarray]]:
    metadata_path = trace_dir / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="ascii"))
    if metadata["schema_version"] != TRACE_SCHEMA_VERSION:
        raise ValueError(f"unsupported trace schema {metadata['schema_version']}")
    if metadata["checkpoint_revision"] != MODEL_REVISION:
        raise ValueError("trace checkpoint revision is not the frozen Qwen revision")
    trace_path = trace_dir / str(metadata["trace_file"])
    if _sha256(trace_path) != metadata["trace_sha256"]:
        raise ValueError("router trace checksum does not match metadata")
    required_arrays = (
        "scores_post_softmax",
        "valid_mask",
        "sample_ordinal",
        "split_index",
        "dataset_index",
    )
    with np.load(trace_path, allow_pickle=False) as archive:
        missing = set(required_arrays) - set(archive.files)
        if missing:
            raise ValueError(f"router trace is missing arrays {sorted(missing)}")
        arrays = {name: archive[name] for name in required_arrays}
    scores = arrays["scores_post_softmax"]
    expected = (
        int(sum(metadata["group_counts"].values())),
        int(metadata["num_layers"]),
        int(metadata["num_experts"]),
        int(metadata["group_size"]),
    )
    if scores.shape != expected:
        raise ValueError(f"trace shape {scores.shape} does not match {expected}")
    dataset_names = metadata.get("dataset_names")
    if not isinstance(dataset_names, list) or not dataset_names:
        raise ValueError("trace metadata has no dataset_names")
    if arrays["dataset_index"].shape != (scores.shape[0],):
        raise ValueError("dataset_index length does not match trace group count")
    if np.any(arrays["dataset_index"] < 0) or np.any(
        arrays["dataset_index"] >= len(dataset_names)
    ):
        raise ValueError("dataset_index contains an out-of-range value")
    if metadata.get("grouping_policy") != (
        "per-sample independent groups; never cross questions"
    ):
        raise ValueError("real search requires per-sample routing groups")
    sample_ordinals = arrays["sample_ordinal"]
    valid_mask = arrays["valid_mask"]
    if sample_ordinals.shape != valid_mask.shape or valid_mask.shape != (
        scores.shape[0],
        scores.shape[3],
    ):
        raise ValueError("trace provenance arrays do not match routing groups")
    if not np.array_equal(sample_ordinals >= 0, valid_mask):
        raise ValueError("valid_mask disagrees with sample provenance")
    for group in sample_ordinals:
        if len(np.unique(group[group >= 0])) > 1:
            raise ValueError("routing group crosses a question boundary")
    for group_index, group_valid in enumerate(valid_mask):
        if np.any(scores[group_index, :, :, ~group_valid]):
            raise ValueError("per-sample tail padding must use zero router scores")
    return metadata, arrays


def hard_top(scores: np.ndarray, top_k: int) -> np.ndarray:
    order = np.argsort(-scores, axis=0, kind="stable")
    result = np.zeros_like(scores, dtype=np.bool_)
    tokens = np.arange(scores.shape[1])
    for rank in range(top_k):
        result[order[rank], tokens] = True
    return result


def collect_margins(
    metadata: dict[str, object], arrays: dict[str, np.ndarray]
) -> tuple[list[dict[str, object]], dict[tuple[int, int, int, str], list[float]]]:
    scores = arrays["scores_post_softmax"]
    split_indices = arrays["split_index"]
    dataset_indices = arrays["dataset_index"]
    dataset_names = list(metadata["dataset_names"])
    top_k = int(metadata["top_k"])
    capacity = int(metadata["capacity"])
    values: dict[tuple[int, int, int, str], list[float]] = defaultdict(list)
    loads: dict[tuple[int, int, int], list[int]] = defaultdict(list)
    binding: dict[tuple[int, int, int], int] = defaultdict(int)
    expert_groups: dict[tuple[int, int, int], int] = defaultdict(int)

    for group_index in range(scores.shape[0]):
        split = int(split_indices[group_index])
        dataset = int(dataset_indices[group_index])
        for layer in range(scores.shape[1]):
            matrix = scores[group_index, layer].astype(np.float64)
            ordered_by_token = np.sort(matrix, axis=0)[::-1]
            values[(split, dataset, layer, "ET_pairwise_topk_boundary_gap")].extend(
                (ordered_by_token[top_k - 1] - ordered_by_token[top_k]).tolist()
            )
            top = hard_top(matrix, top_k)
            layer_loads = np.sum(top, axis=1)
            loads[(split, dataset, layer)].extend(int(value) for value in layer_loads)
            binding[(split, dataset, layer)] += int(np.sum(layer_loads > capacity))
            expert_groups[(split, dataset, layer)] += matrix.shape[0]
            for expert in range(matrix.shape[0]):
                selected = np.sort(matrix[expert, top[expert]])[::-1]
                load = len(selected)
                if load > capacity:
                    literal_gap = float(selected[capacity - 1] - selected[capacity])
                    values[(split, dataset, layer, "GT_literal_U_Uplus1_gap")].append(
                        literal_gap
                    )
                    values[
                        (
                            split,
                            dataset,
                            layer,
                            "GT_effective_capacity_boundary_gap",
                        )
                    ].append(literal_gap)
                else:
                    values[(split, dataset, layer, "GT_literal_U_Uplus1_gap")].append(
                        0.0
                    )
                    if load:
                        values[(split, dataset, layer, "GT_selected_zero_gap")].append(
                            float(selected[-1])
                        )
                if load > 1:
                    values[
                        (split, dataset, layer, "GT_adjacent_selected_rank_gap")
                    ].extend((selected[:-1] - selected[1:]).tolist())

    rows: list[dict[str, object]] = []
    structural_topk = 0.5 * (2.0 * 0.9 / (64.0 - 1.0))
    threshold = -0.9 + (top_k - 0.5) * 1.8 / (64.0 - 1.0)
    structural_topk /= max(abs(0.9 - threshold), abs(-0.9 - threshold))
    split_dataset_pairs = sorted(
        {
            (int(split), int(dataset))
            for split, dataset in zip(split_indices, dataset_indices)
        }
    )
    for split, dataset in split_dataset_pairs:
        for layer in range(scores.shape[1]):
            values[(split, dataset, layer, "ET_topk_half_integer_structural")].append(
                structural_topk
            )
            values[(split, dataset, layer, "GT_rank_interval_structural")].append(
                0.5 / int(metadata["group_size"])
            )
            load_values = loads[(split, dataset, layer)]
            for site in sorted(
                key[3]
                for key in values
                if key[0] == split and key[1] == dataset and key[2] == layer
            ):
                site_values = values[(split, dataset, layer, site)]
                if not site_values:
                    continue
                row: dict[str, object] = {
                    "model": metadata["model_name"],
                    "checkpoint_revision": metadata["checkpoint_revision"],
                    "split": SPLIT_NAMES[split],
                    "dataset": dataset_names[dataset],
                    "layer": layer,
                    "site": site,
                    "trace_kind": "real_model_post_softmax",
                    "load_min": min(load_values),
                    "load_median": float(np.median(load_values)),
                    "load_max": max(load_values),
                    "capacity": capacity,
                    "capacity_binding_rate": binding[(split, dataset, layer)]
                    / expert_groups[(split, dataset, layer)],
                }
                row.update(search.summarize(site_values))
                rows.append(row)
    return rows, values


def epsilon_policy(
    margin_values: dict[tuple[int, int, int, str], list[float]],
) -> tuple[list[float], dict[str, object]]:
    calibration = 0

    def combined(site: str) -> np.ndarray:
        return np.asarray(
            [
                value
                for (split, _dataset, _layer, name), values in margin_values.items()
                if split == calibration and name == site
                for value in values
            ],
            dtype=np.float64,
        )

    et = combined("ET_pairwise_topk_boundary_gap")
    adjacent = combined("GT_adjacent_selected_rank_gap")
    binding = combined("GT_effective_capacity_boundary_gap")
    quantiles = {
        "et_q01": float(np.quantile(et, 0.01)),
        "et_q05": float(np.quantile(et, 0.05)),
        "gt_adjacent_q01": float(np.quantile(adjacent, 0.01)),
        "gt_binding_q01": float(np.quantile(binding, 0.01)) if len(binding) else None,
    }
    proposed = [
        search.BASELINE_EPSILON,
        quantiles["et_q01"],
        quantiles["gt_adjacent_q01"],
    ]
    if quantiles["gt_binding_q01"] is not None:
        proposed.append(float(quantiles["gt_binding_q01"]))
    clipped = [min(0.25, max(2.0**-20, float(value))) for value in proposed]
    epsilon_grid: list[float] = []
    for value in sorted(clipped):
        if not epsilon_grid or abs(math.log2(value / epsilon_grid[-1])) > 0.2:
            epsilon_grid.append(value)
    policy = {
        "selection_split": "calibration",
        "coverage_failure_rho": 0.01,
        "policy": "baseline plus calibration 1-percent ET, binding-GT, and adjacent-rank gaps",
        "quantiles": quantiles,
        "epsilon_grid": epsilon_grid,
        "held_out_test_read": False,
    }
    return epsilon_grid, policy


def _robust_comparison_bits(candidate: search.Candidate) -> float:
    return -math.log2(candidate.robust_sign_error / 2.0)


def generate_candidates(
    epsilon_grid: Sequence[float], coarse_grid: int, fine_grid: int
) -> list[search.Candidate]:
    baseline = search.generate_candidate(
        search.BASELINE_DEGREES,
        grid_size=max(4096, fine_grid),
        candidate_id="baseline_current",
        source="current_15x15x27_reproduced",
    )
    selected: list[search.Candidate] = [baseline]
    for epsilon_index, epsilon in enumerate(epsilon_grid):
        front = search.discover_dp_candidates(
            coarse_grid,
            epsilon=epsilon,
            max_depth=18,
            max_multiplications=38,
            max_stages=6,
        )
        chosen_degrees: set[tuple[int, ...]] = set()
        for target_bits in (5.0, 7.0, 9.0, 11.0):
            eligible = [
                item for item in front if _robust_comparison_bits(item) >= target_bits
            ]
            if eligible:
                chosen_degrees.add(
                    min(
                        eligible,
                        key=lambda item: (
                            item.bootstrap_proxy,
                            item.multiplications,
                            item.depth,
                            -_robust_comparison_bits(item),
                        ),
                    ).degrees
                )
        if front:
            chosen_degrees.add(
                min(front, key=lambda item: item.robust_sign_error).degrees
            )
            chosen_degrees.add(
                min(front, key=lambda item: (item.multiplications, item.depth)).degrees
            )
        epsilon_label = (
            f"{epsilon:.3e}".replace(".", "p").replace("-", "m").replace("+", "")
        )
        for degrees in sorted(chosen_degrees):
            try:
                item = search.generate_candidate(
                    degrees,
                    epsilon=epsilon,
                    grid_size=fine_grid,
                    candidate_id=f"lee_eps_{epsilon_label}_"
                    + "x".join(map(str, degrees)),
                    source=f"real_calibration_epsilon_grid_{epsilon_index}",
                )
            except RuntimeError:
                continue
            if not any(
                other.epsilon == item.epsilon and other.degrees == item.degrees
                for other in selected
            ):
                selected.append(item)
    return selected


def _critical_case_indices(
    metadata: dict[str, object], arrays: dict[str, np.ndarray], split: int, limit: int
) -> list[tuple[int, int]]:
    scores = arrays["scores_post_softmax"]
    groups = np.flatnonzero(arrays["split_index"] == split)
    dataset_indices = arrays["dataset_index"]
    top_k = int(metadata["top_k"])
    ranked: list[tuple[float, int, int, int]] = []
    for group in groups:
        for layer in range(scores.shape[1]):
            ordered = np.sort(scores[group, layer], axis=0)[::-1]
            minimum = float(np.min(ordered[top_k - 1] - ordered[top_k]))
            ranked.append((minimum, int(dataset_indices[group]), int(group), layer))
    ranked.sort()
    chosen: list[tuple[int, int]] = []
    used_strata: set[tuple[int, int]] = set()
    for _minimum, dataset, group, layer in ranked:
        stratum = (dataset, layer)
        if stratum not in used_strata:
            chosen.append((group, layer))
            used_strata.add(stratum)
            if len(chosen) == limit:
                return chosen
    for _minimum, _dataset, group, layer in ranked:
        if (group, layer) not in chosen:
            chosen.append((group, layer))
            if len(chosen) == limit:
                break
    return chosen


def make_cases(
    metadata: dict[str, object],
    arrays: dict[str, np.ndarray],
    split: int,
    limit: int,
    trace_path: Path,
) -> list[search.RoutingCase]:
    indices = _critical_case_indices(metadata, arrays, split, limit)
    scores = arrays["scores_post_softmax"]
    return [
        search.RoutingCase(
            name=f"qwen_{SPLIT_NAMES[split]}_g{group}_l{layer}",
            experts=int(metadata["num_experts"]),
            top_k=int(metadata["top_k"]),
            capacity=int(metadata["capacity"]),
            scores=scores[group, layer].astype(np.float64),
            trace_path=trace_path,
            trace_kind="real_model_post_softmax",
            model=str(metadata["model_name"]),
            layer=str(layer),
            split=SPLIT_NAMES[split],
        )
        for group, layer in indices
    ]


def _row(
    stage: str,
    cases: Sequence[search.RoutingCase],
    candidates: tuple[
        search.Candidate, search.Candidate, search.Candidate, search.Candidate
    ],
    per_case: Sequence[dict[str, float | int]],
) -> dict[str, object]:
    aggregate = search._aggregate_metrics(per_case)
    calls = search.cmp_call_counts(cases[0])
    bootstraps = sum(
        count * candidate.bootstrap_proxy for count, candidate in zip(calls, candidates)
    )
    multiplications = sum(
        count * candidate.multiplications for count, candidate in zip(calls, candidates)
    )
    et_decisions = len(cases) * cases[0].experts * cases[0].group_size
    hard_selected = sum(int(np.sum(search.hard_routing(case)[1])) for case in cases)
    return {
        "search_stage": stage,
        "evaluation_split": cases[0].split,
        "case_count": len(cases),
        "et_pair_candidate": candidates[0].candidate_id,
        "et_topk_candidate": candidates[1].candidate_id,
        "gt_pair_candidate": candidates[2].candidate_id,
        "gt_indicator_candidate": candidates[3].candidate_id,
        "estimated_bootstrap_ops": bootstraps,
        "estimated_ct_ct_multiplication_ops": multiplications,
        "support_loss": aggregate["et_topk_support_mismatch"]
        + aggregate["gt_topu_support_mismatch"],
        "et_topk_mismatch_rate": aggregate["et_topk_support_mismatch"] / et_decisions,
        "gt_topu_mismatch_rate": aggregate["gt_topu_support_mismatch"]
        / max(1, hard_selected),
        "rank_row_mismatch_rate": aggregate["rank_row_mismatch"]
        / max(1, hard_selected),
        **aggregate,
    }


def evaluate_configuration(
    cases: Sequence[search.RoutingCase],
    candidates: tuple[
        search.Candidate, search.Candidate, search.Candidate, search.Candidate
    ],
    stage: str,
    executor: concurrent.futures.ProcessPoolExecutor | None = None,
) -> dict[str, object]:
    if executor is None:
        metrics = [search.routing_metrics(case, *candidates) for case in cases]
    else:
        metrics = list(
            executor.map(
                _routing_metrics_task,
                ((case, candidates) for case in cases),
                chunksize=1,
            )
        )
    return _row(stage, cases, candidates, metrics)


def _routing_metrics_task(
    task: tuple[
        search.RoutingCase,
        tuple[
            search.Candidate,
            search.Candidate,
            search.Candidate,
            search.Candidate,
        ],
    ],
) -> dict[str, float | int]:
    case, candidates = task
    return search.routing_metrics(case, *candidates)


def shared_search(
    cases: Sequence[search.RoutingCase],
    candidates: Sequence[search.Candidate],
    executor: concurrent.futures.ProcessPoolExecutor | None = None,
) -> list[dict[str, object]]:
    rows = [
        evaluate_configuration(cases, (candidate,) * 4, "shared", executor)
        for candidate in candidates
    ]
    return search._pareto(rows)


def site_shortlists(
    cases: Sequence[search.RoutingCase],
    candidates: Sequence[search.Candidate],
    limit: int,
    executor: concurrent.futures.ProcessPoolExecutor | None = None,
) -> tuple[list[list[search.Candidate]], list[dict[str, object]]]:
    baseline = next(
        item for item in candidates if item.candidate_id == "baseline_current"
    )
    baseline_row = evaluate_configuration(
        cases, (baseline,) * 4, "site_ablation", executor
    )
    shortlists = []
    ablations = []
    for site in range(4):
        site_rows: list[tuple[search.Candidate, dict[str, object]]] = []
        for candidate in candidates:
            configuration = [baseline] * 4
            configuration[site] = candidate
            row = evaluate_configuration(
                cases, tuple(configuration), f"site_{site}_ablation", executor
            )
            site_rows.append((candidate, row))
            ablations.append(row)
        safe = [
            (candidate, row)
            for candidate, row in site_rows
            if not search._is_search_failure(row)
            and float(row["support_loss"]) <= float(baseline_row["support_loss"])
            and float(row["rank_row_mismatch"])
            <= float(baseline_row["rank_row_mismatch"])
            and float(row["rank_row_overlap"])
            <= float(baseline_row["rank_row_overlap"])
        ]
        safe.sort(
            key=lambda item: (
                float(item[1]["estimated_bootstrap_ops"]),
                float(item[1]["estimated_ct_ct_multiplication_ops"]),
                float(item[1]["scored_mask_rmse"]),
            )
        )
        chosen = [baseline]
        for candidate, _row_value in safe:
            if candidate.candidate_id not in {
                existing.candidate_id for existing in chosen
            }:
                chosen.append(candidate)
            if len(chosen) == limit:
                break
        shortlists.append(chosen)
    return shortlists, ablations


def site_specific_search(
    cases: Sequence[search.RoutingCase],
    candidates_by_site: Sequence[Sequence[search.Candidate]],
    executor: concurrent.futures.ProcessPoolExecutor | None = None,
) -> list[dict[str, object]]:
    rows = []
    for configuration in itertools.product(*candidates_by_site):
        rows.append(
            evaluate_configuration(cases, configuration, "site_specific", executor)
        )
    return search._pareto(rows)


def unique_configurations(
    rows: Sequence[dict[str, object]],
) -> list[dict[str, object]]:
    fields = (
        "et_pair_candidate",
        "et_topk_candidate",
        "gt_pair_candidate",
        "gt_indicator_candidate",
    )
    unique = {}
    for row in rows:
        unique[tuple(row[field] for field in fields)] = row
    return list(unique.values())


def validate_rows(
    rows: Sequence[dict[str, object]],
    cases: Sequence[search.RoutingCase],
    candidates: Sequence[search.Candidate],
    executor: concurrent.futures.ProcessPoolExecutor | None = None,
) -> list[dict[str, object]]:
    by_id = {item.candidate_id: item for item in candidates}
    result = []
    for row in rows:
        configuration = tuple(
            by_id[str(row[field])]
            for field in (
                "et_pair_candidate",
                "et_topk_candidate",
                "gt_pair_candidate",
                "gt_indicator_candidate",
            )
        )
        result.append(
            evaluate_configuration(cases, configuration, "validation", executor)
        )
    return result


def freeze_allocation(rows: Sequence[dict[str, object]]) -> dict[str, object]:
    valid = [row for row in rows if not search._is_search_failure(row)]
    exact = [
        row
        for row in valid
        if float(row["support_loss"]) == 0.0
        and float(row["rank_row_mismatch"]) == 0.0
        and float(row["rank_row_overlap"]) == 0.0
    ]
    pool = exact or valid
    if not pool:
        raise RuntimeError("no range-safe validation configuration can be frozen")
    if exact:
        selected = min(
            pool,
            key=lambda row: (
                float(row["estimated_bootstrap_ops"]),
                float(row["estimated_ct_ct_multiplication_ops"]),
                float(row["scored_mask_rmse"]),
            ),
        )
        policy = "minimum estimated cost under zero support/row mismatch on validation stress cases"
    else:
        selected = min(
            pool,
            key=lambda row: (
                float(row["support_loss"]),
                float(row["rank_row_mismatch"]),
                float(row["estimated_bootstrap_ops"]),
                float(row["estimated_ct_ct_multiplication_ops"]),
            ),
        )
        policy = "fallback minimum validation support/row loss; no exact feasible point"
    fields = (
        "et_pair_candidate",
        "et_topk_candidate",
        "gt_pair_candidate",
        "gt_indicator_candidate",
    )
    return {
        **{field: selected[field] for field in fields},
        "selection_split": "validation",
        "selection_policy": policy,
        "held_out_test_read": False,
        "validation_metrics": {
            key: selected[key]
            for key in (
                "support_loss",
                "rank_row_mismatch",
                "rank_row_overlap",
                "estimated_bootstrap_ops",
                "estimated_ct_ct_multiplication_ops",
                "rank_mask_rmse",
                "scored_mask_rmse",
            )
        },
    }


def cheddar_config(
    frozen: dict[str, object], candidates: Sequence[search.Candidate]
) -> dict[str, object]:
    by_id = {candidate.candidate_id: candidate for candidate in candidates}
    fields = {
        "et_pair": "et_pair_candidate",
        "et_topk": "et_topk_candidate",
        "gt_pair": "gt_pair_candidate",
        "gt_indicator": "gt_indicator_candidate",
    }
    sites = {}
    for site, field in fields.items():
        candidate = by_id[str(frozen[field])]
        stages = []
        for index, stage in enumerate(candidate.stages):
            if index + 1 == len(candidate.stages):
                output_scale = 0.5
            else:
                output_scale = 1.0 / candidate.stages[index + 1].cheb_scale
            coefficients = np.asarray(stage.coefficients) * output_scale
            stages.append(
                {
                    "degree": stage.degree,
                    "depth": search.DEGREE_COST[stage.degree][0],
                    "coefficients": [float(value) for value in coefficients],
                }
            )
        sites[site] = {
            "candidate_id": candidate.candidate_id,
            "epsilon": candidate.epsilon,
            "eta": candidate.eta,
            "stages": stages,
            "bootstrap_after_stages": list(candidate.bootstrap_after_stages),
            "plain_validation_tolerance": min(
                0.49, max(5e-3, 0.625 * candidate.sign_error)
            ),
        }
    return {
        "schema_version": 1,
        "coefficient_basis": (
            "normalized standard Chebyshev T_j(x); each non-final output is "
            "divided by the next stage domain scale and final 0.5 is absorbed"
        ),
        "sites": sites,
    }


def catalog_rows(candidates: Iterable[search.Candidate]) -> list[dict[str, object]]:
    rows = []
    for candidate in candidates:
        metrics = search.primitive_metrics(candidate, scan_size=100_001)
        rows.append(
            {
                "candidate_id": candidate.candidate_id,
                "source": candidate.source,
                "epsilon": candidate.epsilon,
                "eta": candidate.eta,
                "degrees": "->".join(map(str, candidate.degrees)),
                "depth": candidate.depth,
                "ct_ct_multiplications": candidate.multiplications,
                "bootstrap_count": candidate.bootstrap_proxy,
                "bootstrap_placement": ";".join(
                    f"after_stage_{index}" for index in candidate.bootstrap_after_stages
                )
                or "none",
                "robust_comparison_bits": _robust_comparison_bits(candidate),
                "stage_cheb_scales": json.dumps(
                    [stage.cheb_scale for stage in candidate.stages],
                    separators=(",", ":"),
                ),
                "stage_domains": json.dumps(
                    [
                        [stage.domain_min, stage.domain_max]
                        for stage in candidate.stages
                    ],
                    separators=(",", ":"),
                ),
                "stage_coefficients": json.dumps(
                    [list(stage.coefficients) for stage in candidate.stages],
                    separators=(",", ":"),
                ),
                **metrics,
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--coarse-grid", type=int, default=128)
    parser.add_argument("--fine-grid", type=int, default=512)
    parser.add_argument("--search-cases", type=int, default=6)
    parser.add_argument("--validation-cases", type=int, default=12)
    parser.add_argument("--site-shortlist", type=int, default=3)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.workers < 1:
        raise ValueError("--workers must be positive")

    metadata, arrays = load_trace(args.trace_dir)
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    print("[1/6] full real-trace margin analysis", flush=True)
    margin_rows, margin_values = collect_margins(metadata, arrays)
    search.write_csv(output / "routing_margin_analysis_real.csv", margin_rows)
    epsilon_grid, policy = epsilon_policy(margin_values)
    (output / "epsilon_policy.json").write_text(
        json.dumps(policy, indent=2, sort_keys=True) + "\n", encoding="ascii"
    )
    print(f"epsilon grid: {epsilon_grid}", flush=True)

    print("[2/6] generating epsilon-aware candidates", flush=True)
    candidates = generate_candidates(epsilon_grid, args.coarse_grid, args.fine_grid)
    print(f"candidate count: {len(candidates)}", flush=True)
    search.write_csv(
        output / "cmp_candidate_catalog_real.csv", catalog_rows(candidates)
    )

    trace_path = args.trace_dir / str(metadata["trace_file"])
    calibration_cases = make_cases(metadata, arrays, 0, args.search_cases, trace_path)
    validation_cases = make_cases(
        metadata, arrays, 1, args.validation_cases, trace_path
    )
    print("[3/6] shared calibration search", flush=True)
    executor = (
        concurrent.futures.ProcessPoolExecutor(max_workers=args.workers)
        if args.workers > 1
        else None
    )
    try:
        shared = shared_search(calibration_cases, candidates, executor)
        print(f"shared Pareto count: {len(shared)}", flush=True)

        print("[4/6] site-specific calibration search", flush=True)
        shortlists, ablations = site_shortlists(
            calibration_cases, candidates, args.site_shortlist, executor
        )
        search.write_csv(output / "cmp_site_ablation_real.csv", ablations)
        site_specific = site_specific_search(calibration_cases, shortlists, executor)
        calibration_pareto = search._pareto(
            unique_configurations(shared + site_specific)
        )
        search.write_csv(output / "cmp_search_pareto_real.csv", calibration_pareto)
        print(f"combined Pareto count: {len(calibration_pareto)}", flush=True)

        print("[5/6] validating frozen calibration Pareto", flush=True)
        validation = validate_rows(
            calibration_pareto, validation_cases, candidates, executor
        )
    finally:
        if executor is not None:
            executor.shutdown()
    search.write_csv(output / "cmp_validation_real.csv", validation)
    frozen = freeze_allocation(validation)
    (output / "frozen_allocation.json").write_text(
        json.dumps(frozen, indent=2, sort_keys=True) + "\n", encoding="ascii"
    )
    (output / "cheddar_cmp_config.json").write_text(
        json.dumps(cheddar_config(frozen, candidates), indent=2, sort_keys=True) + "\n",
        encoding="ascii",
    )

    packing = search.routing_packing(calibration_cases[0])
    result_metadata = {
        "trace_metadata": str((args.trace_dir / "metadata.json").resolve()),
        "checkpoint_revision": metadata["checkpoint_revision"],
        "candidate_count": len(candidates),
        "calibration_case_count": len(calibration_cases),
        "validation_case_count": len(validation_cases),
        "site_shortlists": [
            [candidate.candidate_id for candidate in shortlist]
            for shortlist in shortlists
        ],
        "held_out_test_read": False,
        "packing": packing,
        "packing_blocker": (
            None
            if packing["capacity_fits_current_layout"]
            else "Qwen U=17 exceeds the current Stage-2 block size 16"
        ),
        "limitations": [
            "Costs are packing-aware operation estimates, not measured CKKS latency.",
            "Only stress subsets run full polynomial routing; margin analysis uses all trace groups/layers.",
            "Zero-padded per-question tail slots participate in search as ordinary routing entries.",
            "Model accuracy is evaluated only after a candidate is frozen on validation.",
        ],
    }
    (output / "real_search_metadata.json").write_text(
        json.dumps(result_metadata, indent=2, sort_keys=True) + "\n", encoding="ascii"
    )
    print(
        "[6/6] real-trace search complete; held-out test remains unopened", flush=True
    )


if __name__ == "__main__":
    main()
