#!/usr/bin/env python3

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import run_cmp_precision_search as search
import run_real_trace_search as real_search
from trace_format import RoutingTraceBuilder, TraceSample


class RoutingTraceBuilderTest(unittest.TestCase):
    def test_each_sample_gets_an_independent_zero_padded_group(self) -> None:
        builder = RoutingTraceBuilder(group_size=4, layer_count=2, expert_count=3)
        for ordinal, split in enumerate(("calibration", "calibration", "validation")):
            logits = np.full((2, 3, 3), float(ordinal), dtype=np.float32)
            scores = np.full_like(logits, 1.0 / 3.0)
            builder.add(
                TraceSample(str(ordinal), "fixture", "train", split),
                scores,
                logits,
                np.arange(3),
            )
        arrays = builder.finish()
        self.assertEqual(arrays["scores_post_softmax"].shape, (3, 2, 3, 4))
        self.assertEqual(arrays["split_index"].tolist(), [0, 0, 1])
        self.assertEqual(arrays["dataset_index"].tolist(), [0, 0, 0])
        self.assertEqual(
            arrays["sample_ordinal"].tolist(),
            [[0, 0, 0, -1], [1, 1, 1, -1], [2, 2, 2, -1]],
        )

    def test_groups_do_not_cross_datasets_within_a_split(self) -> None:
        builder = RoutingTraceBuilder(group_size=4, layer_count=1, expert_count=2)
        for ordinal, dataset in enumerate(
            ("dataset_a", "dataset_a", "dataset_b", "dataset_b")
        ):
            logits = np.full((1, 3, 2), float(ordinal), dtype=np.float32)
            scores = np.full_like(logits, 0.5)
            builder.add(
                TraceSample(str(ordinal), dataset, "train", "calibration"),
                scores,
                logits,
                np.arange(3),
            )
        arrays = builder.finish()
        self.assertEqual(arrays["scores_post_softmax"].shape, (4, 1, 2, 4))
        self.assertEqual(builder.dataset_names, ["dataset_a", "dataset_b"])
        self.assertEqual(arrays["dataset_index"].tolist(), [0, 0, 1, 1])
        self.assertEqual(
            arrays["sample_ordinal"].tolist(),
            [
                [0, 0, 0, -1],
                [1, 1, 1, -1],
                [2, 2, 2, -1],
                [3, 3, 3, -1],
            ],
        )

    def test_incomplete_group_has_explicit_dummy_provenance(self) -> None:
        builder = RoutingTraceBuilder(group_size=4, layer_count=1, expert_count=2)
        logits = np.zeros((1, 3, 2), dtype=np.float32)
        scores = np.full_like(logits, 0.5)
        builder.add(
            TraceSample("sample", "fixture", "train", "test"),
            scores,
            logits,
            np.arange(3),
        )
        arrays = builder.finish()
        self.assertEqual(arrays["split_index"].tolist(), [2])
        self.assertEqual(arrays["valid_mask"].tolist(), [[True, True, True, False]])
        self.assertEqual(arrays["sample_ordinal"].tolist(), [[0, 0, 0, -1]])
        self.assertTrue(np.all(arrays["scores_post_softmax"][0, :, :, 3] == 0.0))

    def test_long_sample_is_split_without_crossing_into_the_next_sample(self) -> None:
        builder = RoutingTraceBuilder(group_size=4, layer_count=1, expert_count=2)
        for ordinal, token_count in enumerate((6, 2)):
            logits = np.full((1, token_count, 2), float(ordinal), dtype=np.float32)
            scores = np.full_like(logits, 0.5)
            builder.add(
                TraceSample(str(ordinal), "fixture", "train", "calibration"),
                scores,
                logits,
                np.arange(token_count),
            )
        arrays = builder.finish()
        self.assertEqual(
            arrays["sample_ordinal"].tolist(),
            [
                [0, 0, 0, 0],
                [0, 0, -1, -1],
                [1, 1, -1, -1],
            ],
        )


class SearchScheduleTest(unittest.TestCase):
    def test_bootstrap_placement_is_derived_from_stage_depths(self) -> None:
        baseline = search.Candidate(
            candidate_id="fixture",
            degrees=(15, 15, 27),
            stages=(),
            epsilon=search.BASELINE_EPSILON,
            eta=search.BASELINE_ETA,
        )
        self.assertEqual(baseline.bootstrap_after_stages, (1,))
        self.assertEqual(baseline.bootstrap_proxy, 1)

    def test_qwen_packing_cost_exposes_rank_row_overflow(self) -> None:
        case = search.RoutingCase(
            name="qwen_fixture",
            experts=60,
            top_k=4,
            capacity=17,
            scores=np.zeros((60, 128)),
            trace_path=Path("fixture.npz"),
        )
        packing = search.routing_packing(case)
        self.assertEqual(packing["stage2_block_size"], 16)
        self.assertEqual(packing["stage2_ciphertexts"], 4)
        self.assertFalse(packing["capacity_fits_current_layout"])
        self.assertEqual(search.cmp_call_counts(case), (10, 4, 20, 8))


class RealMarginTest(unittest.TestCase):
    def test_real_search_loads_zero_padded_per_sample_trace(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            trace_dir = Path(directory)
            trace_path = trace_dir / "router_traces.npz"
            scores = np.zeros((1, 1, 2, 4), dtype=np.float32)
            scores[0, 0, :, :3] = 0.5
            np.savez_compressed(
                trace_path,
                scores_post_softmax=scores,
                valid_mask=np.asarray([[True, True, True, False]]),
                sample_ordinal=np.asarray([[0, 0, 0, -1]], dtype=np.int32),
                split_index=np.asarray([0], dtype=np.int8),
                dataset_index=np.asarray([0], dtype=np.int8),
            )
            metadata = {
                "schema_version": 2,
                "checkpoint_revision": real_search.MODEL_REVISION,
                "trace_file": trace_path.name,
                "trace_sha256": real_search._sha256(trace_path),
                "group_counts": {"calibration": 1, "validation": 0, "test": 0},
                "num_layers": 1,
                "num_experts": 2,
                "group_size": 4,
                "dataset_names": ["fixture"],
                "grouping_policy": (
                    "per-sample independent groups; never cross questions"
                ),
                "top_k": 1,
                "capacity": 2,
                "model_name": "fixture",
            }
            (trace_dir / "metadata.json").write_text(
                json.dumps(metadata), encoding="ascii"
            )

            loaded_metadata, arrays = real_search.load_trace(trace_dir)
            cases = real_search.make_cases(loaded_metadata, arrays, 0, 1, trace_path)
            self.assertEqual(len(cases), 1)
            self.assertEqual(cases[0].group_size, 4)
            self.assertTrue(np.all(cases[0].scores[:, 3] == 0.0))

    def test_margin_rows_are_separated_by_dataset_and_layer(self) -> None:
        builder = RoutingTraceBuilder(group_size=4, layer_count=2, expert_count=3)
        for ordinal, dataset in enumerate(("dataset_a", "dataset_b")):
            logits = np.arange(24, dtype=np.float32).reshape(2, 4, 3)
            logits += ordinal
            logits -= np.max(logits, axis=2, keepdims=True)
            scores = np.exp(logits)
            scores /= np.sum(scores, axis=2, keepdims=True)
            builder.add(
                TraceSample(str(ordinal), dataset, "train", "calibration"),
                scores,
                logits,
                np.arange(4),
            )
        arrays = builder.finish()
        metadata = {
            "model_name": "fixture",
            "checkpoint_revision": real_search.MODEL_REVISION,
            "dataset_names": builder.dataset_names,
            "top_k": 1,
            "capacity": 2,
            "group_size": 4,
        }
        rows, values = real_search.collect_margins(metadata, arrays)
        self.assertEqual({row["dataset"] for row in rows}, {"dataset_a", "dataset_b"})
        self.assertEqual({row["layer"] for row in rows}, {0, 1})
        self.assertTrue(all(len(key) == 4 for key in values))

    def test_padding_slots_participate_in_search_statistics(self) -> None:
        builder = RoutingTraceBuilder(group_size=4, layer_count=1, expert_count=2)
        logits = np.zeros((1, 3, 2), dtype=np.float32)
        scores = np.full_like(logits, 0.5)
        builder.add(
            TraceSample("sample", "fixture", "train", "calibration"),
            scores,
            logits,
            np.arange(3),
        )
        arrays = builder.finish()
        metadata = {
            "model_name": "fixture",
            "checkpoint_revision": real_search.MODEL_REVISION,
            "dataset_names": builder.dataset_names,
            "top_k": 1,
            "capacity": 2,
            "group_size": 4,
        }
        _rows, values = real_search.collect_margins(metadata, arrays)
        et_gaps = values[(0, 0, 0, "ET_pairwise_topk_boundary_gap")]
        self.assertEqual(len(et_gaps), 4)
        self.assertEqual(et_gaps[-1], 0.0)


if __name__ == "__main__":
    unittest.main()
