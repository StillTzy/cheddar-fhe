"""Array format shared by real-model router trace extraction and search."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Sequence

import numpy as np


TRACE_SCHEMA_VERSION = 1
SPLIT_NAMES = ("calibration", "validation", "test")


@dataclass(frozen=True)
class TraceSample:
    sample_id: str
    dataset: str
    dataset_split: str
    search_split: str


class RoutingTraceBuilder:
    """Pack per-sample router outputs into fixed-size routing groups.

    Samples are split before packing. A group never crosses a search split or
    dataset, but it may contain tokens from multiple samples in the same
    split/dataset. By default, incomplete tail groups are discarded so dummy
    scores cannot distort GT ranking or capacity measurements.
    """

    def __init__(self, group_size: int, layer_count: int, expert_count: int) -> None:
        if group_size <= 0 or layer_count <= 0 or expert_count <= 0:
            raise ValueError("trace dimensions must be positive")
        self.group_size = group_size
        self.layer_count = layer_count
        self.expert_count = expert_count
        self.samples: list[TraceSample] = []
        self.dataset_names: list[str] = []
        self._pending: dict[
            tuple[str, str], list[tuple[np.ndarray, np.ndarray, int, np.ndarray]]
        ] = defaultdict(list)

    def add(
        self,
        sample: TraceSample,
        post_softmax: np.ndarray,
        pre_softmax: np.ndarray,
        token_positions: Sequence[int] | np.ndarray,
    ) -> None:
        if sample.search_split not in SPLIT_NAMES:
            raise ValueError(f"unsupported search split {sample.search_split!r}")
        if post_softmax.ndim != 3 or post_softmax.shape[0] != self.layer_count:
            raise ValueError(
                "post_softmax must have shape [layer, token, expert], got "
                f"{post_softmax.shape}"
            )
        if post_softmax.shape != pre_softmax.shape:
            raise ValueError("pre/post router arrays must have identical shapes")
        if post_softmax.shape[2] != self.expert_count:
            raise ValueError("router expert dimension does not match metadata")
        positions = np.asarray(token_positions, dtype=np.int32)
        if positions.shape != (post_softmax.shape[1],):
            raise ValueError("token_positions length does not match router tokens")
        if not np.all(np.isfinite(post_softmax)) or not np.all(
            np.isfinite(pre_softmax)
        ):
            raise ValueError("router trace contains NaN or Inf")
        row_sums = np.sum(post_softmax.astype(np.float64), axis=2)
        if not np.allclose(row_sums, 1.0, atol=2e-5, rtol=2e-5):
            raise ValueError("post-softmax router rows do not sum to one")

        sample_ordinal = len(self.samples)
        self.samples.append(sample)
        if sample.dataset not in self.dataset_names:
            self.dataset_names.append(sample.dataset)
        self._pending[(sample.search_split, sample.dataset)].append(
            (
                np.asarray(post_softmax, dtype=np.float32),
                np.asarray(pre_softmax, dtype=np.float32),
                sample_ordinal,
                positions,
            )
        )

    def finish(self, keep_incomplete: bool = False) -> dict[str, np.ndarray]:
        post_groups: list[np.ndarray] = []
        pre_groups: list[np.ndarray] = []
        valid_groups: list[np.ndarray] = []
        sample_groups: list[np.ndarray] = []
        position_groups: list[np.ndarray] = []
        split_indices: list[int] = []
        dataset_indices: list[int] = []

        for split_index, split in enumerate(SPLIT_NAMES):
            for dataset_index, dataset in enumerate(self.dataset_names):
                pending = self._pending[(split, dataset)]
                if not pending:
                    continue
                post = np.concatenate([item[0] for item in pending], axis=1)
                pre = np.concatenate([item[1] for item in pending], axis=1)
                sample_ordinals = np.concatenate(
                    [
                        np.full(item[0].shape[1], item[2], dtype=np.int32)
                        for item in pending
                    ]
                )
                positions = np.concatenate([item[3] for item in pending])
                token_count = post.shape[1]
                group_count = token_count // self.group_size
                if keep_incomplete and token_count % self.group_size:
                    group_count += 1
                for group_index in range(group_count):
                    begin = group_index * self.group_size
                    end = min(begin + self.group_size, token_count)
                    valid = end - begin
                    if valid < self.group_size and not keep_incomplete:
                        continue
                    post_group = np.zeros(
                        (self.layer_count, self.expert_count, self.group_size),
                        dtype=np.float32,
                    )
                    pre_group = np.zeros_like(post_group)
                    post_group[:, :, :valid] = np.transpose(
                        post[:, begin:end, :], (0, 2, 1)
                    )
                    pre_group[:, :, :valid] = np.transpose(
                        pre[:, begin:end, :], (0, 2, 1)
                    )
                    valid_mask = np.zeros(self.group_size, dtype=np.bool_)
                    valid_mask[:valid] = True
                    sample_group = np.full(self.group_size, -1, dtype=np.int32)
                    position_group = np.full(self.group_size, -1, dtype=np.int32)
                    sample_group[:valid] = sample_ordinals[begin:end]
                    position_group[:valid] = positions[begin:end]
                    post_groups.append(post_group)
                    pre_groups.append(pre_group)
                    valid_groups.append(valid_mask)
                    sample_groups.append(sample_group)
                    position_groups.append(position_group)
                    split_indices.append(split_index)
                    dataset_indices.append(dataset_index)

        if not post_groups:
            raise ValueError("no complete routing groups were produced")
        return {
            "scores_post_softmax": np.stack(post_groups),
            "logits_pre_softmax": np.stack(pre_groups),
            "valid_mask": np.stack(valid_groups),
            "sample_ordinal": np.stack(sample_groups),
            "token_position": np.stack(position_groups),
            "split_index": np.asarray(split_indices, dtype=np.int8),
            "dataset_index": np.asarray(dataset_indices, dtype=np.int8),
        }
