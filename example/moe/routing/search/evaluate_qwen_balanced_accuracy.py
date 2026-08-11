#!/usr/bin/env python3

"""Evaluate exact and polynomial balanced routing in Qwen and DeepSeek MoE."""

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
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


MODEL_REVISIONS = {
    "qwen": "1a758c50ecb6350748b9ce0a99d2352fd9fc11c9",
    "deepseek": "521d2bc4fb69a3f3ae565310fcc3b65f97af2580",
    "deepseek_chat": "eefd8ac7e8dc90e095129fe1a537d5e236b2e57c",
}
MODEL_REVISION = MODEL_REVISIONS["qwen"]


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
        padded_expert_count: int,
        top_k: int,
        candidates: dict[str, CompositePolynomial],
        model_family: str = "qwen",
    ) -> None:
        if padded_expert_count < expert_count:
            raise ValueError("padded expert count is smaller than the model")
        self.group_size = group_size
        self.capacity = capacity
        self.expert_count = expert_count
        self.padded_expert_count = padded_expert_count
        self.top_k = top_k
        self.candidates = candidates
        self.model_family = model_family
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

    def _exact_masks(
        self, scores: torch.Tensor, valid_mask: torch.Tensor
    ) -> torch.Tensor:
        group_count = scores.shape[0]
        top_order = torch.argsort(scores, dim=2, descending=True, stable=True)
        top = torch.zeros_like(scores, dtype=torch.bool)
        top.scatter_(2, top_order[:, :, : self.top_k], True)
        top &= valid_mask[:, :, None]
        masks = torch.zeros(
            (group_count, self.expert_count, self.capacity, self.group_size),
            device=scores.device,
            dtype=torch.float32,
        )
        for group in range(group_count):
            for expert in range(self.expert_count):
                selected = torch.nonzero(
                    top[group, :, expert], as_tuple=False
                ).flatten()
                if selected.numel() == 0:
                    continue
                order = torch.argsort(
                    scores[group, selected, expert], descending=True, stable=True
                )
                retained = selected[order[: self.capacity]]
                masks[
                    group,
                    expert,
                    torch.arange(retained.numel(), device=scores.device),
                    retained,
                ] = 1.0
        return masks

    def _polynomial_masks(
        self, scores: torch.Tensor, valid_mask: torch.Tensor
    ) -> torch.Tensor:
        group_count = scores.shape[0]
        padded = torch.zeros(
            (group_count, self.group_size, self.padded_expert_count),
            device=scores.device,
            dtype=torch.float32,
        )
        padded[:, :, : self.expert_count] = scores
        et_pair = self.candidates["et_pair"]
        et_topk = self.candidates["et_topk"]
        gt_pair = self.candidates["gt_pair"]
        gt_indicator = self.candidates["gt_indicator"]

        differences = padded[:, :, :, None] - padded[:, :, None, :]
        comparisons = self._complementary(et_pair, differences)
        losses = torch.sum(1.0 - comparisons, dim=3).transpose(1, 2)
        norm_range = 0.9
        expert_denominator = float(self.padded_expert_count - 1)
        scale = 2.0 * norm_range / expert_denominator
        offset = -norm_range * (1.0 + 1.0 / expert_denominator)
        threshold = (
            -norm_range + (self.top_k - 0.5) * 2.0 * norm_range / expert_denominator
        )
        max_shift = max(abs(norm_range - threshold), abs(-norm_range - threshold))
        normalized = -(losses * scale + offset - threshold) / max_shift
        top_masks = et_topk.compare(normalized, self.diagnostics)[
            :, : self.expert_count
        ]
        selected_scores = padded[:, :, : self.expert_count].transpose(1, 2) * top_masks

        differences = selected_scores[:, :, :, None] - selected_scores[:, :, None, :]
        comparisons = self._complementary(gt_pair, differences)
        wins = torch.sum(comparisons, dim=3) + 0.5
        ranks = torch.arange(self.capacity, device=scores.device, dtype=torch.float32)[
            None, None, :, None
        ]
        shifted = (
            wins[:, :, None, :] / self.group_size
            - (self.group_size - ranks) / self.group_size
        )
        half_width = 0.5 / self.group_size
        lower = gt_indicator.compare(shifted + half_width, self.diagnostics)
        upper = 1.0 - gt_indicator.compare(shifted - half_width, self.diagnostics)
        return lower * upper * valid_mask[:, None, None, :]

    def masks(self, scores: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        if self.mode == "exact":
            return self._exact_masks(scores, valid_mask)
        if self.mode == "polynomial":
            return self._polynomial_masks(scores, valid_mask)
        raise ValueError(f"unknown routing mode {self.mode}")

    def forward_block(
        self, block: torch.nn.Module, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, sequence_length, hidden_dim = hidden_states.shape
        flat = hidden_states.reshape(-1, hidden_dim)
        if self.model_family == "qwen":
            router_logits = block.gate(flat)
        elif self.model_family in {"deepseek", "deepseek_chat"}:
            router_logits = F.linear(flat, block.gate.weight)
        else:
            raise ValueError(f"unsupported model family {self.model_family}")
        router_logits_by_sample = router_logits.reshape(
            batch_size, sequence_length, self.expert_count
        )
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
        group_hidden_rows = []
        group_score_rows = []
        group_valid_rows = []
        destinations: list[tuple[int, torch.Tensor]] = []
        for batch_index in range(batch_size):
            positions = torch.nonzero(
                active_mask[batch_index], as_tuple=False
            ).flatten()
            for begin in range(0, positions.numel(), self.group_size):
                group_positions = positions[begin : begin + self.group_size]
                token_count = group_positions.numel()
                group_hidden = torch.zeros(
                    (self.group_size, hidden_dim),
                    device=hidden_states.device,
                    dtype=hidden_states.dtype,
                )
                group_scores = torch.zeros(
                    (self.group_size, self.expert_count),
                    device=hidden_states.device,
                    dtype=torch.float32,
                )
                group_valid = torch.zeros(
                    self.group_size, device=hidden_states.device, dtype=torch.bool
                )
                group_hidden[:token_count] = hidden_states[batch_index, group_positions]
                group_scores[:token_count] = torch.softmax(
                    router_logits_by_sample[batch_index, group_positions],
                    dim=1,
                    dtype=torch.float32,
                )
                group_valid[:token_count] = True
                group_hidden_rows.append(group_hidden)
                group_score_rows.append(group_scores)
                group_valid_rows.append(group_valid)
                destinations.append((batch_index, group_positions))
                counter = (
                    "full_group_execution_count"
                    if token_count == self.group_size
                    else "tail_group_execution_count"
                )
                self.diagnostics[counter] += 1

        output = torch.zeros_like(hidden_states)
        if group_hidden_rows:
            grouped_hidden = torch.stack(group_hidden_rows)
            grouped_scores = torch.stack(group_score_rows)
            grouped_valid = torch.stack(group_valid_rows)
            masks = self.masks(grouped_scores, grouped_valid)
            mask_dtype = masks.to(grouped_hidden.dtype)
            dispatched = torch.einsum("neug,ngd->neud", mask_dtype, grouped_hidden)
            expert_outputs = torch.empty_like(dispatched)
            for expert, expert_layer in enumerate(block.experts):
                expert_input = dispatched[:, expert].reshape(-1, hidden_dim)
                expert_outputs[:, expert] = expert_layer(expert_input).reshape(
                    dispatched.shape[0], self.capacity, hidden_dim
                )
            scored_masks = mask_dtype * grouped_scores.transpose(1, 2)[
                :, :, None, :
            ].to(grouped_hidden.dtype)
            grouped_output = torch.einsum(
                "neug,neud->ngd", scored_masks, expert_outputs
            )
            for group, (batch_index, positions) in enumerate(destinations):
                output[batch_index, positions] = grouped_output[
                    group, : positions.numel()
                ]

        self.diagnostics["active_layer_token_count"] += int(active_mask.sum().item())
        if self.model_family == "qwen":
            shared_output = block.shared_expert(flat)
            shared_output = (
                torch.sigmoid(block.shared_expert_gate(flat)) * shared_output
            )
            output = output + shared_output.reshape(
                batch_size, sequence_length, hidden_dim
            )
        else:
            output = output + block.shared_experts(hidden_states)
        return output, router_logits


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


def _evaluate_choice_loglikelihood(
    model: torch.nn.Module,
    tokenizer: Any,
    protocol: BalancedRoutingProtocol | None,
    records: Sequence[dict[str, Any]],
    result_label: str,
    device: str,
    max_length: int,
    batch_size: int,
    progress_every: int,
) -> list[dict[str, Any]]:
    predictions: list[dict[str, Any]] = []
    completed = 0
    for begin in range(0, len(records), batch_size):
        batch_records = records[begin : begin + batch_size]
        sequences: list[list[int]] = []
        context_lengths: list[int] = []
        continuation_ids: list[list[int]] = []
        choice_ranges: list[tuple[int, int]] = []
        for record in batch_records:
            contexts = record.get("choice_contexts")
            continuations = record.get("choice_continuations")
            if not contexts or not continuations or len(contexts) != len(continuations):
                raise ValueError(
                    "choice loglikelihood requires aligned choice_contexts and "
                    "choice_continuations in the manifest"
                )
            choice_begin = len(sequences)
            for context, continuation in zip(contexts, continuations):
                context_ids = tokenizer.encode(context, add_special_tokens=False)
                candidate_ids = tokenizer.encode(continuation, add_special_tokens=False)
                if not context_ids or not candidate_ids:
                    raise ValueError(
                        "choice context and continuation must tokenize nonempty"
                    )
                overflow = max(0, len(context_ids) + len(candidate_ids) - max_length)
                if overflow >= len(context_ids):
                    raise ValueError(
                        "max length leaves no context token for choice scoring"
                    )
                context_ids = context_ids[overflow:]
                sequences.append(context_ids + candidate_ids)
                context_lengths.append(len(context_ids))
                continuation_ids.append(candidate_ids)
            choice_ranges.append((choice_begin, len(sequences)))

        maximum_length = max(map(len, sequences))
        input_ids = []
        attention_masks = []
        for sequence in sequences:
            padding_length = maximum_length - len(sequence)
            input_ids.append([tokenizer.pad_token_id] * padding_length + sequence)
            attention_masks.append([0] * padding_length + [1] * len(sequence))
        encoded = {
            "input_ids": torch.tensor(input_ids, device=device),
            "attention_mask": torch.tensor(attention_masks, device=device),
        }
        if protocol is not None:
            protocol.set_active_token_mask(encoded["attention_mask"])
        with torch.inference_mode():
            output = model(**encoded, use_cache=False)
        log_probabilities = F.log_softmax(output.logits.float(), dim=-1)
        raw_scores = []
        normalized_scores = []
        for choice_index, candidate_ids in enumerate(continuation_ids):
            padding_length = maximum_length - len(sequences[choice_index])
            context_length = context_lengths[choice_index]
            total = 0.0
            for offset, token_id in enumerate(candidate_ids):
                position = padding_length + context_length + offset - 1
                total += float(
                    log_probabilities[choice_index, position, token_id].item()
                )
            raw_scores.append(total)
            normalized_scores.append(total / len(candidate_ids))

        for record, (choice_begin, choice_end) in zip(batch_records, choice_ranges):
            score_metric = "raw" if record["dataset"] == "winogrande" else "normalized"
            all_scores = raw_scores if score_metric == "raw" else normalized_scores
            choice_scores = all_scores[choice_begin:choice_end]
            prediction = int(np.argmax(choice_scores))
            predictions.append(
                {
                    "mode": result_label,
                    "sample_id": record["sample_id"],
                    "dataset": record["dataset"],
                    "search_split": record["search_split"],
                    "answer_index": int(record["answer_index"]),
                    "prediction": prediction,
                    "correct": prediction == int(record["answer_index"]),
                    "score_metric": score_metric,
                    "choice_logits": choice_scores,
                }
            )
            completed += 1
        if completed % progress_every < len(batch_records) or completed == len(records):
            print(f"[{result_label}] completed {completed}/{len(records)}", flush=True)
    return predictions


def _evaluate_mode(
    model: torch.nn.Module,
    tokenizer: Any,
    protocol: BalancedRoutingProtocol | None,
    records: Sequence[dict[str, Any]],
    routing_mode: str | None,
    result_label: str,
    device: str,
    max_length: int,
    batch_size: int,
    progress_every: int,
    scoring: str,
    use_chat_template: bool,
) -> list[dict[str, Any]]:
    if protocol is not None:
        if routing_mode is None:
            raise ValueError("balanced evaluation requires a routing mode")
        protocol.mode = routing_mode
        protocol.reset_diagnostics()
    if scoring == "choice_loglikelihood":
        return _evaluate_choice_loglikelihood(
            model,
            tokenizer,
            protocol,
            records,
            result_label,
            device,
            max_length,
            batch_size,
            progress_every,
        )
    predictions: list[dict[str, Any]] = []
    records_by_dataset: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        records_by_dataset[record["dataset"]].append(record)
    completed = 0
    for dataset_records in records_by_dataset.values():
        labels = _choice_labels(dataset_records[0]["dataset"])
        label_ids = []
        for label in labels:
            tokens = tokenizer.encode(" " + label, add_special_tokens=False)
            if len(tokens) != 1:
                raise ValueError(
                    f"choice label {label!r} is not one model token: {tokens}"
                )
            label_ids.append(tokens[0])
        for begin in range(0, len(dataset_records), batch_size):
            batch_records = dataset_records[begin : begin + batch_size]
            prompts = [record["prompt"] for record in batch_records]
            if use_chat_template:
                prompts = [
                    tokenizer.apply_chat_template(
                        [
                            {
                                "role": "user",
                                "content": (
                                    prompt.removesuffix("\nAnswer:")
                                    + "\nRespond with only the letter of the correct choice."
                                ),
                            }
                        ],
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                    for prompt in prompts
                ]
            encoded = tokenizer(
                prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
                add_special_tokens=not use_chat_template,
            )
            encoded = {name: value.to(device) for name, value in encoded.items()}
            attention_mask = encoded["attention_mask"]
            if protocol is not None:
                protocol.set_active_token_mask(attention_mask)
            with torch.inference_mode():
                output = model(**encoded, use_cache=False)
            final_positions = attention_mask.sum(dim=1) - 1
            for batch_index, record in enumerate(batch_records):
                choice_logits = (
                    output.logits[
                        batch_index,
                        int(final_positions[batch_index].item()),
                        label_ids,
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
            if completed % progress_every < len(batch_records) or completed == len(
                records
            ):
                print(
                    f"[{result_label}] completed {completed}/{len(records)}",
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
    parser.add_argument(
        "--model-family", choices=tuple(MODEL_REVISIONS), default="qwen"
    )
    parser.add_argument("--revision")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--allocation", type=Path, action="append", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--split", choices=("validation", "test", "benchmark"), default="validation"
    )
    parser.add_argument("--allow-held-out-test", action="store_true")
    parser.add_argument(
        "--mode",
        action="append",
        choices=("native", "exact", "polynomial"),
        help="evaluation mode; defaults to exact and polynomial",
    )
    parser.add_argument("--dataset", action="append")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument(
        "--scoring",
        choices=("label", "choice_loglikelihood"),
        default="label",
    )
    parser.add_argument("--use-chat-template", action="store_true")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--progress-every", type=int, default=50)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--padded-experts", type=int, default=64)
    parser.add_argument("--capacity", type=int, default=17)
    parser.add_argument("--seed", type=int, default=20260731)
    args = parser.parse_args()
    if args.use_chat_template and args.scoring != "label":
        raise ValueError("chat template is currently supported only for label scoring")
    frozen_revision = MODEL_REVISIONS[args.model_family]
    if args.revision is None:
        args.revision = frozen_revision
    if args.revision != frozen_revision:
        raise ValueError("model revision differs from the frozen search checkpoint")
    if args.split == "test" and not args.allow_held_out_test:
        raise ValueError(
            "held-out test requires --allow-held-out-test after allocation freeze"
        )
    if args.batch_size < 1 or args.progress_every < 1:
        raise ValueError("batch size and progress interval must be positive")
    modes = args.mode or ["exact", "polynomial"]
    if len(set(modes)) != len(modes):
        raise ValueError("evaluation modes must be unique")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    records = _manifest(args.manifest, args.split, args.limit)
    if args.dataset:
        requested_datasets = set(args.dataset)
        records = [row for row in records if row["dataset"] in requested_datasets]
        if not records:
            raise ValueError("dataset filter removed every manifest record")
    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        local_files_only=True,
        trust_remote_code=args.model_family != "qwen",
    )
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
        trust_remote_code=args.model_family != "qwen",
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    ).to(args.device)
    model.eval()
    expert_count = (
        model.config.num_experts
        if args.model_family == "qwen"
        else model.config.n_routed_experts
    )
    moe_layer_count = sum(
        1 for layer in model.model.layers if hasattr(layer.mlp, "experts")
    )
    predictions = []
    diagnostics = {}
    if "native" in modes:
        predictions.extend(
            _evaluate_mode(
                model,
                tokenizer,
                None,
                records,
                None,
                "native",
                args.device,
                args.max_length,
                args.batch_size,
                args.progress_every,
                args.scoring,
                args.use_chat_template,
            )
        )

    if any(mode in modes for mode in ("exact", "polynomial")):
        protocol = BalancedRoutingProtocol(
            group_size=args.group_size,
            capacity=args.capacity,
            expert_count=expert_count,
            padded_expert_count=args.padded_experts,
            top_k=model.config.num_experts_per_tok,
            candidates=allocations[0][2],
            model_family=args.model_family,
        )
        for layer in model.model.layers:
            block = layer.mlp
            if not hasattr(block, "experts"):
                continue

            if args.model_family == "qwen":

                def balanced_forward(
                    bound_block: torch.nn.Module, hidden_states: torch.Tensor
                ) -> tuple[torch.Tensor, torch.Tensor]:
                    return protocol.forward_block(bound_block, hidden_states)

            else:

                def balanced_forward(
                    bound_block: torch.nn.Module, hidden_states: torch.Tensor
                ) -> torch.Tensor:
                    return protocol.forward_block(bound_block, hidden_states)[0]

            block.forward = types.MethodType(balanced_forward, block)

        if "exact" in modes:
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
                    args.batch_size,
                    args.progress_every,
                    args.scoring,
                    args.use_chat_template,
                )
            )
            diagnostics["exact"] = dict(protocol.diagnostics)
        if "polynomial" in modes:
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
                        args.batch_size,
                        args.progress_every,
                        args.scoring,
                        args.use_chat_template,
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
        if not exact or not polynomial:
            continue
        common_ids = sorted(set(exact) & set(polynomial))
        comparison = {
            "allocation": str(path.resolve()),
            "exact_prediction_agreement": float(
                np.mean(
                    [
                        exact[sample_id]["prediction"]
                        == polynomial[sample_id]["prediction"]
                        for sample_id in common_ids
                    ]
                )
            ),
            "mean_choice_score_rmse": float(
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
                        for sample_id in common_ids
                    ]
                )
            ),
        }
        if args.scoring == "label":
            comparison["mean_choice_logit_rmse"] = comparison["mean_choice_score_rmse"]
        comparison_results[result_label] = comparison
    metadata = {
        "model_family": args.model_family,
        "model_revision": args.revision,
        "scoring": args.scoring,
        "prompt_format": "chat_template" if args.use_chat_template else "plain",
        "split": args.split,
        "sample_count": len(records),
        "datasets": sorted({row["dataset"] for row in records}),
        "routing_group_policy": (
            "each sample is partitioned independently into groups; each final "
            f"group is zero-padded to G={args.group_size} and never crosses samples"
        ),
        "routing_configuration": {
            "model_experts": int(expert_count),
            "moe_layers": moe_layer_count,
            "padded_experts": args.padded_experts,
            "top_k": int(model.config.num_experts_per_tok),
            "capacity": args.capacity,
        },
        "allocation_comparisons": comparison_results,
        "routing_diagnostics": diagnostics,
    }
    (args.output_dir / "model_accuracy_metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="ascii"
    )


if __name__ == "__main__":
    main()
