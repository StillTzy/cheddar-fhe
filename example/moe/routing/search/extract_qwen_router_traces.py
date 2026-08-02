#!/usr/bin/env python3

"""Extract per-layer Qwen1.5-MoE scores consumed by FHE routing."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from trace_format import (
    SPLIT_NAMES,
    TRACE_SCHEMA_VERSION,
    RoutingTraceBuilder,
    TraceSample,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_manifest(path: Path) -> list[dict[str, Any]]:
    records = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            required = {
                "sample_id",
                "dataset",
                "dataset_split",
                "search_split",
                "prompt",
            }
            missing = required - record.keys()
            if missing:
                raise ValueError(
                    f"manifest line {line_number} missing {sorted(missing)}"
                )
            if record["search_split"] not in SPLIT_NAMES:
                raise ValueError(
                    f"manifest line {line_number} has invalid search_split"
                )
            records.append(record)
    if not records:
        raise ValueError("manifest is empty")
    return records


def _layers(model: torch.nn.Module) -> list[torch.nn.Module]:
    base = getattr(model, "model", None)
    layers = getattr(base, "layers", None)
    if layers is None:
        raise TypeError("expected a Qwen2Moe model with model.layers")
    result = list(layers)
    if not result or any(not hasattr(layer.mlp, "gate") for layer in result):
        raise TypeError("not every Qwen layer exposes mlp.gate")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--model-id", default="Qwen/Qwen1.5-MoE-A2.7B")
    parser.add_argument("--revision", required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument(
        "--keep-incomplete-groups",
        action="store_true",
        help="deprecated compatibility flag; per-sample tail groups are always retained",
    )
    parser.add_argument("--seed", type=int, default=20260731)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    records = _load_manifest(args.manifest)
    tokenizer = AutoTokenizer.from_pretrained(
        args.model, local_files_only=True, use_fast=True
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        local_files_only=True,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    ).to(args.device)
    model.eval()
    layers = _layers(model)
    config = model.config
    if config.num_experts != 60 or config.num_experts_per_tok != 4:
        raise ValueError(
            f"expected Qwen E=60/K=4, got E={config.num_experts}/K={config.num_experts_per_tok}"
        )
    builder = RoutingTraceBuilder(
        group_size=args.group_size,
        layer_count=len(layers),
        expert_count=config.num_experts,
    )

    captured_logits: list[torch.Tensor | None] = [None] * len(layers)
    captured_scores: list[torch.Tensor | None] = [None] * len(layers)
    handles = []
    for layer_index, layer in enumerate(layers):

        def capture(
            _module: torch.nn.Module,
            _inputs: tuple[torch.Tensor, ...],
            output: torch.Tensor,
            index: int = layer_index,
        ) -> None:
            detached = output.detach()
            captured_logits[index] = detached.float().cpu()
            captured_scores[index] = torch.softmax(
                detached, dim=-1, dtype=torch.float32
            ).cpu()

        handles.append(layer.mlp.gate.register_forward_hook(capture))

    sample_metadata = []
    try:
        for sample_index, record in enumerate(records):
            captured_logits[:] = [None] * len(layers)
            captured_scores[:] = [None] * len(layers)
            encoded = tokenizer(
                record["prompt"],
                return_tensors="pt",
                truncation=True,
                max_length=args.max_length,
                add_special_tokens=True,
            )
            input_ids = encoded["input_ids"].to(args.device)
            attention_mask = encoded.get("attention_mask")
            if attention_mask is not None:
                attention_mask = attention_mask.to(args.device)
            with torch.inference_mode():
                model(
                    input_ids=input_ids, attention_mask=attention_mask, use_cache=False
                )
            if any(value is None for value in captured_logits) or any(
                value is None for value in captured_scores
            ):
                missing = [
                    index
                    for index, (logits, scores) in enumerate(
                        zip(captured_logits, captured_scores)
                    )
                    if logits is None or scores is None
                ]
                raise RuntimeError(f"router hooks did not run for layers {missing}")
            logits = np.stack(
                [value.numpy() for value in captured_logits if value is not None]
            )
            scores = np.stack(
                [value.numpy() for value in captured_scores if value is not None]
            )
            token_count = input_ids.shape[1]
            if logits.shape != (len(layers), token_count, config.num_experts):
                raise RuntimeError(f"unexpected router trace shape {logits.shape}")
            builder.add(
                TraceSample(
                    sample_id=record["sample_id"],
                    dataset=record["dataset"],
                    dataset_split=record["dataset_split"],
                    search_split=record["search_split"],
                ),
                scores,
                logits,
                np.arange(token_count, dtype=np.int32),
            )
            sample_metadata.append(
                {
                    "sample_ordinal": sample_index,
                    "sample_id": record["sample_id"],
                    "dataset": record["dataset"],
                    "dataset_split": record["dataset_split"],
                    "dataset_row_index": record.get("dataset_row_index"),
                    "search_split": record["search_split"],
                    "token_count": token_count,
                    "prompt_sha256": hashlib.sha256(
                        record["prompt"].encode("utf-8")
                    ).hexdigest(),
                }
            )
            print(
                f"[{sample_index + 1}/{len(records)}] {record['sample_id']} tokens={token_count}",
                flush=True,
            )
    finally:
        for handle in handles:
            handle.remove()

    arrays = builder.finish()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    trace_path = args.output_dir / "router_traces.npz"
    np.savez_compressed(trace_path, **arrays)
    group_counts = {
        name: int(np.sum(arrays["split_index"] == index))
        for index, name in enumerate(SPLIT_NAMES)
    }
    dataset_group_counts = {
        split_name: {
            dataset: int(
                np.sum(
                    (arrays["split_index"] == split_index)
                    & (arrays["dataset_index"] == dataset_index)
                )
            )
            for dataset_index, dataset in enumerate(builder.dataset_names)
        }
        for split_index, split_name in enumerate(SPLIT_NAMES)
    }
    metadata = {
        "schema_version": TRACE_SCHEMA_VERSION,
        "model_name": args.model_id,
        "checkpoint_path": str(args.model.resolve()),
        "checkpoint_revision": args.revision,
        "transformers_version": transformers.__version__,
        "torch_version": torch.__version__,
        "tokenizer_revision": args.revision,
        "manifest_path": str(args.manifest.resolve()),
        "manifest_sha256": _sha256(args.manifest),
        "trace_sha256": _sha256(trace_path),
        "trace_file": trace_path.name,
        "score_stage": "post_softmax_all_experts",
        "softmax_execution_device": args.device,
        "softmax_dtype": "float32",
        "pre_softmax_logits_included": True,
        "num_layers": len(layers),
        "num_experts": config.num_experts,
        "top_k": config.num_experts_per_tok,
        "norm_topk_prob": config.norm_topk_prob,
        "shared_experts_participate_in_routing": False,
        "group_size": args.group_size,
        "capacity_factor": 2.0,
        "capacity": int(
            2.0 * args.group_size * config.num_experts_per_tok / config.num_experts
        ),
        "tie_breaking": "stable lower expert/token index",
        "extraction_dtype": "float32 after bf16 model gate matmul",
        "grouping_policy": "per-sample independent groups; never cross questions",
        "incomplete_group_policy": "each sample tail is zero padded and retained",
        "padding_search_policy": (
            "valid_mask records provenance; CMP search treats zero-padded slots "
            "as ordinary routing entries"
        ),
        "dataset_names": builder.dataset_names,
        "group_counts": group_counts,
        "dataset_group_counts": dataset_group_counts,
        "sample_count": len(sample_metadata),
        "samples": sample_metadata,
        "seed": args.seed,
    }
    (args.output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="ascii"
    )
    print(
        json.dumps({"trace": str(trace_path), "group_counts": group_counts}, indent=2)
    )


if __name__ == "__main__":
    main()
