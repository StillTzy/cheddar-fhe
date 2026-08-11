#!/usr/bin/env python3

"""Create a deterministic Qwen MoE calibration manifest from paper datasets."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
import time
import zipfile
from pathlib import Path
from typing import Any, Callable
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import urlopen


def _multiple_choice(question: str, labels: list[str], choices: list[str]) -> str:
    rendered = "\n".join(f"{label}. {choice}" for label, choice in zip(labels, choices))
    return f"Question: {question}\nChoices:\n{rendered}\nAnswer:"


BenchmarkFields = tuple[str, int, list[str], list[str]]


def _openbook(row: dict[str, Any]) -> BenchmarkFields:
    labels = list(row["choices"]["label"])
    choices = list(row["choices"]["text"])
    question = row["question_stem"]
    return (
        _multiple_choice(question, labels, choices),
        labels.index(row["answerKey"]),
        [question] * len(choices),
        [" " + choice for choice in choices],
    )


def _arc(row: dict[str, Any]) -> BenchmarkFields:
    labels = list(row["choices"]["label"])
    choices = list(row["choices"]["text"])
    question = row["question"]
    context = f"Question: {question}\nAnswer:"
    return (
        _multiple_choice(question, labels, choices),
        labels.index(row["answerKey"]),
        [context] * len(choices),
        [" " + choice for choice in choices],
    )


def _piqa(row: dict[str, Any]) -> BenchmarkFields:
    choices = [row["sol1"], row["sol2"]]
    context = f"Question: {row['goal']}\nAnswer:"
    return (
        _multiple_choice(row["goal"], ["A", "B"], choices),
        int(row["label"]),
        [context] * len(choices),
        [" " + choice for choice in choices],
    )


def _winogrande(row: dict[str, Any]) -> BenchmarkFields:
    question = row["sentence"].replace("_", "____")
    prefix, suffix = row["sentence"].split("_", maxsplit=1)
    options = [row["option1"], row["option2"]]
    return (
        _multiple_choice(question, ["A", "B"], options),
        int(row["answer"]) - 1,
        [prefix + option for option in options],
        [suffix] * len(options),
    )


DATASETS: dict[str, tuple[str, str, Callable[[dict[str, Any]], BenchmarkFields]]] = {
    "openbookqa": ("allenai/openbookqa", "main", _openbook),
    "arc_challenge": ("allenai/ai2_arc", "ARC-Challenge", _arc),
    "piqa": ("ybisk/piqa", "plain_text", _piqa),
    "winogrande": ("allenai/winogrande", "winogrande_xl", _winogrande),
}

BENCHMARK_EVAL_SPLITS = {
    "openbookqa": "test",
    "arc_challenge": "test",
    # The public test labels are unavailable for PIQA and WinoGrande.
    "piqa": "validation",
    "winogrande": "validation",
}

PIQA_TRAIN_URL = (
    "https://storage.googleapis.com/ai2-mosaic/public/physicaliqa/"
    "physicaliqa-train-dev.zip"
)
SOURCE_ARCHIVES: dict[str, dict[str, str]] = {}


def _search_split(index: int, count: int) -> str:
    calibration_end = (count * 2) // 3
    validation_end = calibration_end + (count - calibration_end) // 2
    if index < calibration_end:
        return "calibration"
    if index < validation_end:
        return "validation"
    return "test"


def _get_json(url: str, timeout: float) -> dict[str, Any]:
    for attempt in range(5):
        try:
            with urlopen(url, timeout=timeout) as response:
                return json.load(response)
        except HTTPError as error:
            if error.code != 429 and error.code < 500:
                raise
            if attempt == 4:
                raise
            time.sleep(2**attempt)
        except (URLError, TimeoutError):
            if attempt == 4:
                raise
            time.sleep(2**attempt)
    raise AssertionError("unreachable")


def _get_bytes(url: str, timeout: float) -> bytes:
    for attempt in range(5):
        try:
            with urlopen(url, timeout=timeout) as response:
                return response.read()
        except HTTPError as error:
            if error.code != 429 and error.code < 500:
                raise
            if attempt == 4:
                raise
            time.sleep(2**attempt)
        except (URLError, TimeoutError):
            if attempt == 4:
                raise
            time.sleep(2**attempt)
    raise AssertionError("unreachable")


def _revision(repo_id: str, timeout: float) -> str:
    payload = _get_json(
        f"https://huggingface.co/api/datasets/{quote(repo_id, safe='/')}", timeout
    )
    return str(payload["sha"])


def _row_count(repo_id: str, config: str, split: str, timeout: float) -> int:
    payload = _get_json(
        "https://datasets-server.huggingface.co/size?"
        + urlencode({"dataset": repo_id}),
        timeout,
    )
    for entry in payload["size"]["splits"]:
        if entry["config"] == config and entry["split"] == split:
            return int(entry["num_rows"])
    raise KeyError(f"datasets-server has no {repo_id}/{config}/{split}")


def _sample_blocks(total: int, count: int, seed: int) -> list[tuple[int, int]]:
    if count > total:
        raise ValueError(f"requested {count} rows from a {total}-row split")
    block_count = min(4, count)
    base_size, remainder = divmod(count, block_count)
    rng = random.Random(seed)
    result = []
    for block in range(block_count):
        length = base_size + (1 if block < remainder else 0)
        region_begin = (block * total) // block_count
        region_end = ((block + 1) * total) // block_count
        maximum_offset = max(region_begin, region_end - length)
        offset = rng.randint(region_begin, maximum_offset)
        result.append((offset, length))
    return result


def _sample_piqa_rows(
    split: str, count: int | None, seed: int, timeout: float
) -> list[tuple[int, dict[str, Any]]]:
    archive = _get_bytes(PIQA_TRAIN_URL, timeout)
    SOURCE_ARCHIVES["ybisk/piqa"] = {
        "url": PIQA_TRAIN_URL,
        "sha256": hashlib.sha256(archive).hexdigest(),
    }
    with zipfile.ZipFile(io.BytesIO(archive)) as bundle:
        prefix = "physicaliqa-train-dev/"
        source_name = {"train": "train", "validation": "dev"}.get(split)
        if source_name is None:
            raise ValueError(f"PIQA split {split!r} has no public labels")
        input_rows = (
            bundle.read(prefix + f"{source_name}.jsonl").decode("utf-8").splitlines()
        )
        labels = (
            bundle.read(prefix + f"{source_name}-labels.lst")
            .decode("utf-8")
            .splitlines()
        )
    if len(input_rows) != len(labels):
        raise RuntimeError("PIQA input and label counts differ")
    result = []
    blocks = (
        [(0, len(input_rows))]
        if count is None
        else _sample_blocks(len(input_rows), count, seed)
    )
    for offset, length in blocks:
        for row_index in range(offset, offset + length):
            row = json.loads(input_rows[row_index])
            row["label"] = int(labels[row_index])
            result.append((row_index, row))
    random.Random(seed).shuffle(result)
    return result


def _sample_rows(
    repo_id: str,
    config: str,
    split: str,
    count: int,
    seed: int,
    timeout: float,
) -> list[tuple[int, dict[str, Any]]]:
    """Fetch four deterministic blocks spread across the source split."""
    if repo_id == "ybisk/piqa":
        return _sample_piqa_rows(split, count, seed, timeout)
    total = _row_count(repo_id, config, split, timeout)
    result: list[tuple[int, dict[str, Any]]] = []
    for offset, length in _sample_blocks(total, count, seed):
        # The datasets-server endpoint rejects large single-page requests. Keep
        # the sampling blocks deterministic, but fetch each block in bounded
        # pages so larger manifests use the same source-row selection policy.
        for page_offset in range(offset, offset + length, 100):
            page_length = min(100, offset + length - page_offset)
            query = urlencode(
                {
                    "dataset": repo_id,
                    "config": config,
                    "split": split,
                    "offset": page_offset,
                    "length": page_length,
                }
            )
            payload = _get_json(
                f"https://datasets-server.huggingface.co/rows?{query}", timeout
            )
            result.extend(
                (int(item["row_idx"]), item["row"]) for item in payload["rows"]
            )
    if len(result) != count:
        raise RuntimeError(f"datasets-server returned {len(result)} of {count} rows")
    random.Random(seed).shuffle(result)
    return result


def _all_rows(
    repo_id: str,
    config: str,
    split: str,
    seed: int,
    timeout: float,
) -> list[tuple[int, dict[str, Any]]]:
    if repo_id == "ybisk/piqa":
        return _sample_piqa_rows(split, None, seed, timeout)
    total = _row_count(repo_id, config, split, timeout)
    result: list[tuple[int, dict[str, Any]]] = []
    for page_offset in range(0, total, 100):
        query = urlencode(
            {
                "dataset": repo_id,
                "config": config,
                "split": split,
                "offset": page_offset,
                "length": min(100, total - page_offset),
            }
        )
        payload = _get_json(
            f"https://datasets-server.huggingface.co/rows?{query}", timeout
        )
        result.extend((int(item["row_idx"]), item["row"]) for item in payload["rows"])
    if [row_index for row_index, _row in result] != list(range(total)):
        raise RuntimeError(f"full {repo_id}/{config}/{split} row order is incomplete")
    random.Random(seed).shuffle(result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples-per-dataset", type=int, default=48)
    parser.add_argument("--seed", type=int, default=20260731)
    parser.add_argument("--source-split", default="train")
    parser.add_argument(
        "--full-benchmark-eval",
        action="store_true",
        help=(
            "use every labeled official evaluation example: OpenBookQA/ARC "
            "test and PIQA/WinoGrande validation"
        ),
    )
    parser.add_argument("--api-timeout", type=float, default=60.0)
    args = parser.parse_args()
    if args.samples_per_dataset < 6:
        raise ValueError("use at least six samples per dataset for three-way splitting")

    records: list[dict[str, Any]] = []
    revisions: dict[str, str] = {}
    for dataset_index, (name, (repo_id, config, formatter)) in enumerate(
        DATASETS.items()
    ):
        revision = _revision(repo_id, args.api_timeout)
        revisions[repo_id] = revision
        source_split = (
            BENCHMARK_EVAL_SPLITS[name]
            if args.full_benchmark_eval
            else args.source_split
        )
        if args.full_benchmark_eval:
            selected = _all_rows(
                repo_id,
                config,
                source_split,
                args.seed + dataset_index,
                args.api_timeout,
            )
        else:
            selected = _sample_rows(
                repo_id,
                config,
                source_split,
                args.samples_per_dataset,
                args.seed + dataset_index,
                args.api_timeout,
            )
        for ordinal, (row_index, row) in enumerate(selected):
            prompt, answer_index, choice_contexts, choice_continuations = formatter(row)
            stable_id = hashlib.sha256(
                f"{repo_id}:{revision}:{source_split}:{row_index}".encode("utf-8")
            ).hexdigest()[:20]
            records.append(
                {
                    "sample_id": f"{name}-{stable_id}",
                    "dataset": name,
                    "dataset_repo": repo_id,
                    "dataset_revision": revision,
                    "dataset_split": source_split,
                    "dataset_row_index": row_index,
                    "search_split": (
                        "benchmark"
                        if args.full_benchmark_eval
                        else _search_split(ordinal, args.samples_per_dataset)
                    ),
                    "prompt": prompt,
                    "choice_contexts": choice_contexts,
                    "choice_continuations": choice_continuations,
                    "answer_index": answer_index,
                }
            )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=True, sort_keys=True) + "\n")
    metadata = {
        "schema_version": 1,
        "seed": args.seed,
        "source_split": (
            BENCHMARK_EVAL_SPLITS if args.full_benchmark_eval else args.source_split
        ),
        "samples_per_dataset": (
            None if args.full_benchmark_eval else args.samples_per_dataset
        ),
        "dataset_revisions": revisions,
        "source_archives": SOURCE_ARCHIVES,
        "sampling_policy": (
            "all examples from each labeled official evaluation split"
            if args.full_benchmark_eval
            else "four deterministic contiguous blocks spread across each source split, then shuffled"
        ),
        "split_policy": (
            "all records are benchmark evaluation records"
            if args.full_benchmark_eval
            else "per-dataset samples: first 2/3 calibration, remainder split equally validation/test"
        ),
        "record_count": len(records),
    }
    args.output.with_suffix(".metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="ascii"
    )


if __name__ == "__main__":
    main()
