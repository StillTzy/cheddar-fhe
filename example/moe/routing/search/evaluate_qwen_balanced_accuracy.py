#!/usr/bin/env python3

"""Evaluate exact and polynomial balanced routing in Qwen1.5-MoE."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import types
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


MODEL_REVISION = "1a758c50ecb6350748b9ce0a99d2352fd9fc11c9"


class CompositePolynomial:
    def __init__(self, row: dict[str, str]) -> None:
        self.candidate_id = row["candidate_id"]
        self.scales = [float(value) for value in json.loads(row["stage_cheb_scales"])]
        self.domains = [
            tuple(map(float, value)) for value in json.loads(row["stage_domains"])
        ]
        self.coefficients = [
            [float(coefficient) for coefficient in stage]
            for stage in json.loads(row["stage_coefficients"])
        ]

    @staticmethod
    def _chebyshev(values: torch.Tensor, coefficients: Sequence[float]) -> torch.Tensor:
        previous = torch.ones_like(values)
        if len(coefficients) == 1:
            return coefficients[0] * previous
        current = values
        result = coefficients[0] * previous + coefficients[1] * current
        for degree in range(2, len(coefficients)):
            following = 2.0 * values * current - previous
            result = result + coefficients[degree] * following
            previous, current = current, following
        return result

    def compare(
        self, values: torch.Tensor, diagnostics: dict[str, float]
    ) -> torch.Tensor:
        output = values.float()
        for scale, domain, coefficients in zip(
            self.scales, self.domains, self.coefficients
        ):
            diagnostics["maximum_stage_input"] = max(
                diagnostics["maximum_stage_input"],
                float(torch.max(torch.abs(output)).item()),
            )
            diagnostics["stage_range_escape_count"] += int(
                torch.count_nonzero(torch.abs(output) > domain[1] + 1e-8).item()
            )
            output = self._chebyshev(output / scale, coefficients)
        result = 0.5 * (output + 1.0)
        diagnostics["nonfinite_count"] += int(
            torch.count_nonzero(~torch.isfinite(result)).item()
        )
        return result


class BalancedRoutingProtocol:
    def __init__(
        self,
        group_size: int,
        capacity: int,
        expert_count: int,
        top_k: int,
        candidates: dict[str, CompositePolynomial],
    ) -> None:
        self.group_size = group_size
        self.capacity = capacity
        self.expert_count = expert_count
        self.top_k = top_k
        self.candidates = candidates
        self.mode = "exact"
        self.active_token_mask: torch.Tensor | None = None
        self.reset_diagnostics()

    def reset_diagnostics(self) -> None:
        self.diagnostics = {
            "maximum_stage_input": 0.0,
            "stage_range_escape_count": 0.0,
            "nonfinite_count": 0.0,
            "active_layer_token_count": 0.0,
            "full_group_execution_count": 0.0,
            "tail_group_execution_count": 0.0,
        }

    def set_active_token_mask(self, mask: torch.Tensor) -> None:
        if mask.ndim != 2:
            raise ValueError("active token mask must have shape [batch, sequence]")
        self.active_token_mask = mask.to(dtype=torch.bool)

    def _complementary(
        self, candidate: CompositePolynomial, differences: torch.Tensor
    ) -> torch.Tensor:
        raw = candidate.compare(differences, self.diagnostics)
        result = 0.5 * (raw + 1.0 - raw.transpose(-1, -2))
        diagonal = torch.arange(result.shape[-1], device=result.device)
        result[..., diagonal, diagonal] = 0.5
        return result

    def _exact_masks(self, scores: torch.Tensor) -> torch.Tensor:
        token_count = scores.shape[0]
        top_order = torch.argsort(scores, dim=1, descending=True, stable=True)
        top = torch.zeros_like(scores, dtype=torch.bool)
        top.scatter_(1, top_order[:, : self.top_k], True)
        masks = torch.zeros(
            (self.expert_count, self.capacity, token_count),
            device=scores.device,
            dtype=torch.float32,
        )
        for expert in range(self.expert_count):
            selected = torch.nonzero(top[:, expert], as_tuple=False).flatten()
            if selected.numel() == 0:
                continue
            order = torch.argsort(
                scores[selected, expert], descending=True, stable=True
            )
            retained = selected[order[: self.capacity]]
            masks[
                expert, torch.arange(retained.numel(), device=scores.device), retained
            ] = 1.0
        return masks

    def _polynomial_masks(self, scores: torch.Tensor) -> torch.Tensor:
        token_count = scores.shape[0]
        padded = torch.zeros(
            (self.group_size, 64), device=scores.device, dtype=torch.float32
        )
        padded[:token_count, : self.expert_count] = scores
        et_pair = self.candidates["et_pair"]
        et_topk = self.candidates["et_topk"]
        gt_pair = self.candidates["gt_pair"]
        gt_indicator = self.candidates["gt_indicator"]

        differences = padded[:, :, None] - padded[:, None, :]
        comparisons = self._complementary(et_pair, differences)
        losses = torch.sum(1.0 - comparisons, dim=2).transpose(0, 1)
        norm_range = 0.9
        scale = 2.0 * norm_range / 63.0
        offset = -norm_range * (1.0 + 1.0 / 63.0)
        threshold = -norm_range + (self.top_k - 0.5) * 2.0 * norm_range / 63.0
        max_shift = max(abs(norm_range - threshold), abs(-norm_range - threshold))
        normalized = -(losses * scale + offset - threshold) / max_shift
        top_masks = et_topk.compare(normalized, self.diagnostics)[: self.expert_count]
        selected_scores = padded[:, : self.expert_count].transpose(0, 1) * top_masks

        differences = selected_scores[:, :, None] - selected_scores[:, None, :]
        comparisons = self._complementary(gt_pair, differences)
        wins = torch.sum(comparisons, dim=2) + 0.5
        ranks = torch.arange(self.capacity, device=scores.device, dtype=torch.float32)[
            None, :, None
        ]
        shifted = (
            wins[:, None, :] / self.group_size
            - (self.group_size - ranks) / self.group_size
        )
        half_width = 0.5 / self.group_size
        lower = gt_indicator.compare(shifted + half_width, self.diagnostics)
        upper = 1.0 - gt_indicator.compare(shifted - half_width, self.diagnostics)
        return (lower * upper)[:, :, :token_count]

    def masks(self, scores: torch.Tensor) -> torch.Tensor:
        if self.mode == "exact":
            return self._exact_masks(scores)
        if self.mode == "polynomial":
            return self._polynomial_masks(scores)
        raise ValueError(f"unknown routing mode {self.mode}")

    def forward_block(
        self, block: torch.nn.Module, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, sequence_length, hidden_dim = hidden_states.shape
        flat = hidden_states.reshape(-1, hidden_dim)
        router_logits = block.gate(flat)
        if self.active_token_mask is None:
            active_mask = torch.ones(
                (batch_size, sequence_length),
                device=hidden_states.device,
                dtype=torch.bool,
            )
        else:
            active_mask = self.active_token_mask
            if active_mask.shape != (batch_size, sequence_length):
                raise ValueError(
                    "active token mask shape does not match MoE hidden states"
                )
            if active_mask.device != hidden_states.device:
                active_mask = active_mask.to(hidden_states.device)
        active_indices = torch.nonzero(
            active_mask.reshape(-1), as_tuple=False
        ).flatten()
        active_hidden = flat[active_indices]
        scores = torch.softmax(
            router_logits[active_indices], dim=1, dtype=torch.float32
        )
        output = torch.zeros_like(flat)
        active_output = torch.zeros_like(active_hidden)
        for begin in range(0, active_hidden.shape[0], self.group_size):
            end = min(begin + self.group_size, active_hidden.shape[0])
            group_hidden = active_hidden[begin:end]
            group_scores = scores[begin:end]
            masks = self.masks(group_scores)
            mask_dtype = masks.to(group_hidden.dtype)
            dispatched = torch.einsum("erg,gd->erd", mask_dtype, group_hidden)
            expert_outputs = torch.empty_like(dispatched)
            for expert, expert_layer in enumerate(block.experts):
                expert_outputs[expert] = expert_layer(dispatched[expert])
            scored_masks = mask_dtype * group_scores.transpose(0, 1)[:, None, :].to(
                group_hidden.dtype
            )
            active_output[begin:end] = torch.einsum(
                "erg,erd->gd", scored_masks, expert_outputs
            )
            if end - begin == self.group_size:
                self.diagnostics["full_group_execution_count"] += 1
            else:
                self.diagnostics["tail_group_execution_count"] += 1

        output[active_indices] = active_output
        self.diagnostics["active_layer_token_count"] += int(active_indices.numel())
        shared_output = block.shared_expert(flat)
        shared_output = torch.sigmoid(block.shared_expert_gate(flat)) * shared_output
        output = output + shared_output
        return output.reshape(batch_size, sequence_length, hidden_dim), router_logits


def _load_catalog(path: Path) -> dict[str, CompositePolynomial]:
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    return {row["candidate_id"]: CompositePolynomial(row) for row in rows}


def _load_allocation(
    path: Path, catalog: dict[str, CompositePolynomial]
) -> dict[str, CompositePolynomial]:
    payload = json.loads(path.read_text(encoding="ascii"))
    fields = {
        "et_pair": "et_pair_candidate",
        "et_topk": "et_topk_candidate",
        "gt_pair": "gt_pair_candidate",
        "gt_indicator": "gt_indicator_candidate",
    }
    result = {}
    for local_name, field in fields.items():
        candidate_id = payload[field]
        if candidate_id not in catalog:
            raise KeyError(
                f"allocation candidate {candidate_id} is absent from catalog"
            )
        result[local_name] = catalog[candidate_id]
    return result


def _manifest(path: Path, split: str, limit: int | None) -> list[dict[str, Any]]:
    records = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    selected = [row for row in records if row["search_split"] == split]
    if limit is not None:
        selected = selected[:limit]
    if not selected:
        raise ValueError(f"manifest contains no {split} records")
    return selected


def _choice_labels(dataset: str) -> list[str]:
    return ["A", "B"] if dataset in {"piqa", "winogrande"} else ["A", "B", "C", "D"]


def _evaluate_mode(
    model: torch.nn.Module,
    tokenizer: Any,
    protocol: BalancedRoutingProtocol,
    records: Sequence[dict[str, Any]],
    routing_mode: str,
    result_label: str,
    device: str,
    max_length: int,
) -> list[dict[str, Any]]:
    protocol.mode = routing_mode
    protocol.reset_diagnostics()
    predictions: list[dict[str, Any]] = []
    records_by_dataset: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        records_by_dataset[record["dataset"]].append(record)
    completed = 0
    for dataset_records in records_by_dataset.values():
        encoded = tokenizer(
            [record["prompt"] for record in dataset_records],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
            add_special_tokens=True,
        )
        encoded = {name: value.to(device) for name, value in encoded.items()}
        attention_mask = encoded["attention_mask"]
        protocol.set_active_token_mask(attention_mask)
        labels = _choice_labels(dataset_records[0]["dataset"])
        label_ids = []
        for label in labels:
            tokens = tokenizer.encode(" " + label, add_special_tokens=False)
            if len(tokens) != 1:
                raise ValueError(
                    f"choice label {label!r} is not one Qwen token: {tokens}"
                )
            label_ids.append(tokens[0])
        with torch.inference_mode():
            output = model(**encoded, use_cache=False)
        final_positions = attention_mask.sum(dim=1) - 1
        for batch_index, record in enumerate(dataset_records):
            choice_logits = (
                output.logits[
                    batch_index, int(final_positions[batch_index].item()), label_ids
                ]
                .float()
                .cpu()
                .numpy()
            )
            prediction = int(np.argmax(choice_logits))
            predictions.append(
                {
                    "mode": result_label,
                    "sample_id": record["sample_id"],
                    "dataset": record["dataset"],
                    "search_split": record["search_split"],
                    "answer_index": int(record["answer_index"]),
                    "prediction": prediction,
                    "correct": prediction == int(record["answer_index"]),
                    "choice_logits": choice_logits.tolist(),
                }
            )
            completed += 1
            print(
                f"[{result_label} {completed}/{len(records)}] {record['sample_id']} "
                f"prediction={prediction} answer={record['answer_index']}",
                flush=True,
            )
    return predictions


def _accuracy_rows(predictions: Sequence[dict[str, Any]]) -> list[dict[str, object]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in predictions:
        grouped[(row["mode"], row["dataset"])].append(row)
    result = []
    by_mode: dict[str, list[float]] = defaultdict(list)
    for (mode, dataset), rows in sorted(grouped.items()):
        accuracy = float(np.mean([row["correct"] for row in rows]))
        by_mode[mode].append(accuracy)
        result.append(
            {"mode": mode, "dataset": dataset, "count": len(rows), "accuracy": accuracy}
        )
    for mode, accuracies in sorted(by_mode.items()):
        result.append(
            {
                "mode": mode,
                "dataset": "macro_average",
                "count": sum(1 for row in predictions if row["mode"] == mode),
                "accuracy": float(np.mean(accuracies)),
            }
        )
    return result


def _write_csv(path: Path, rows: Sequence[dict[str, object]]) -> None:
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--revision", default=MODEL_REVISION)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--allocation", type=Path, action="append", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--allow-held-out-test", action="store_true")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--seed", type=int, default=20260731)
    args = parser.parse_args()
    if args.revision != MODEL_REVISION:
        raise ValueError("model revision differs from the frozen search checkpoint")
    if args.split == "test" and not args.allow_held_out_test:
        raise ValueError(
            "held-out test requires --allow-held-out-test after allocation freeze"
        )

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    records = _manifest(args.manifest, args.split, args.limit)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    catalog = _load_catalog(args.catalog)
    allocations = [
        (path.stem, path, _load_allocation(path, catalog)) for path in args.allocation
    ]
    allocation_labels = [label for label, _path, _candidates in allocations]
    if len(set(allocation_labels)) != len(allocation_labels):
        raise ValueError("allocation filenames must have unique stems")
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        local_files_only=True,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    ).to(args.device)
    model.eval()
    protocol = BalancedRoutingProtocol(
        group_size=128,
        capacity=17,
        expert_count=model.config.num_experts,
        top_k=model.config.num_experts_per_tok,
        candidates=allocations[0][2],
    )
    for layer in model.model.layers:
        block = layer.mlp

        def balanced_forward(
            bound_block: torch.nn.Module, hidden_states: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            return protocol.forward_block(bound_block, hidden_states)

        block.forward = types.MethodType(balanced_forward, block)

    predictions = []
    diagnostics = {}
    predictions.extend(
        _evaluate_mode(
            model,
            tokenizer,
            protocol,
            records,
            "exact",
            "exact",
            args.device,
            args.max_length,
        )
    )
    diagnostics["exact"] = dict(protocol.diagnostics)
    for label, _path, allocation in allocations:
        result_label = f"polynomial:{label}"
        protocol.candidates = allocation
        predictions.extend(
            _evaluate_mode(
                model,
                tokenizer,
                protocol,
                records,
                "polynomial",
                result_label,
                args.device,
                args.max_length,
            )
        )
        diagnostics[result_label] = dict(protocol.diagnostics)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "predictions.jsonl").open("w", encoding="ascii") as stream:
        for row in predictions:
            stream.write(json.dumps(row, sort_keys=True) + "\n")
    _write_csv(args.output_dir / "model_accuracy.csv", _accuracy_rows(predictions))
    exact = {row["sample_id"]: row for row in predictions if row["mode"] == "exact"}
    comparison_results = {}
    for label, path, _allocation in allocations:
        result_label = f"polynomial:{label}"
        polynomial = {
            row["sample_id"]: row for row in predictions if row["mode"] == result_label
        }
        comparison_results[result_label] = {
            "allocation": str(path.resolve()),
            "exact_prediction_agreement": float(
                np.mean(
                    [
                        exact[sample_id]["prediction"]
                        == polynomial[sample_id]["prediction"]
                        for sample_id in exact
                    ]
                )
            ),
            "mean_choice_logit_rmse": float(
                np.mean(
                    [
                        math.sqrt(
                            np.mean(
                                (
                                    np.asarray(exact[sample_id]["choice_logits"])
                                    - np.asarray(polynomial[sample_id]["choice_logits"])
                                )
                                ** 2
                            )
                        )
                        for sample_id in exact
                    ]
                )
            ),
        }
    metadata = {
        "model_revision": args.revision,
        "split": args.split,
        "sample_count": len(records),
        "routing_group_policy": (
            "within each dataset, concatenate attention-mask-valid tokens in "
            "manifest order into groups of 128 at every MoE layer"
        ),
        "allocation_comparisons": comparison_results,
        "routing_diagnostics": diagnostics,
    }
    (args.output_dir / "model_accuracy_metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="ascii"
    )


if __name__ == "__main__":
    main()
