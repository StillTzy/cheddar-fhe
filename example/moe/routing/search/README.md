# Routing CMP Precision Search

This directory contains the version-controlled implementation for the MoE
routing comparison-precision study. Generated CSV/JSON results and the research
reports remain under:

```text
artifacts/cmp_precision_search/
```

The current concise experiment status is in [CURRENT_STATUS.md](CURRENT_STATUS.md).
Runtime behavior remains backward-compatible: without `--cmp-config`, all four
comparison sites use the original `15 -> 15 -> boot -> 27` baseline.

The current runner reproduces the `15 -> 15 -> 27` baseline, generates
Lee-style odd minimax candidates, analyzes the existing deterministic synthetic
routing traces, and performs shared and site-specific plaintext searches.
Synthetic results are smoke-test evidence only; they are not real-model MoE
calibration results.

Run from the repository root:

```bash
PYTHONUNBUFFERED=1 python3 \
  example/moe/routing/search/run_cmp_precision_search.py \
  --grid-size 1024
```

The default result directory is `artifacts/cmp_precision_search`. Use
`--output-dir PATH` to write generated CSV/JSON files elsewhere. The runner
requires NumPy and SciPy.

Generated files:

```text
cmp_candidate_catalog.csv
routing_margin_analysis.csv
cmp_search_pareto.csv
search_metadata.json
```

The runner does not modify the Cheddar or ckks-framework CMP implementation,
and it does not edit paper sources.

## Real Qwen traces

The real-data path freezes the official checkpoint revision. Every benchmark
question is partitioned independently into G-sized routing groups; groups never
cross question boundaries, and each question's final group is zero-padded to G.
The CMP search treats those zero slots as ordinary routing entries, matching the
fixed-size FHE view. `valid_mask` is retained only as trace provenance. Raw
manifests, checkpoints, and traces are intentionally ignored by Git.

This policy is trace schema 2. Schema-1 traces and their search results used
cross-question packing and must be regenerated; the search runner rejects them
instead of silently mixing the two protocols.

Create the manifest from the four datasets named in the paper:

```bash
python3 example/moe/routing/search/prepare_benchmark_manifest.py \
  --output example/moe/routing/search/benchmark_manifests/qwen_paper_suite.jsonl
```

The frozen model is `Qwen/Qwen1.5-MoE-A2.7B` at revision
`1a758c50ecb6350748b9ce0a99d2352fd9fc11c9`. Extract all 24 layers on an
otherwise idle GPU (the container sees the selected host GPU as `cuda:0`):

```bash
docker run --rm --gpus device=7 --ipc=host \
  -v /data/home/ziyutang/fhe-dev-container/workspace:/workspace \
  -w /workspace/cheddar-fhe \
  verlai/verl:app-verl0.6-transformers4.56.1-sglang0.5.2-mcore0.13.0-te2.2 \
  python example/moe/routing/search/extract_qwen_router_traces.py \
    --model /workspace/models/Qwen1.5-MoE-A2.7B \
    --revision 1a758c50ecb6350748b9ce0a99d2352fd9fc11c9 \
    --manifest example/moe/routing/search/benchmark_manifests/qwen_paper_suite.jsonl \
    --output-dir example/moe/routing/search/real_traces/qwen1.5-moe-a2.7b
```

Run the calibration/validation search. The default command never reads the
held-out test split:

```bash
python3 example/moe/routing/search/run_real_trace_search.py \
  --trace-dir example/moe/routing/search/real_traces/qwen1.5-moe-a2.7b \
  --output-dir artifacts/cmp_precision_search/qwen_real
```

The real Qwen protocol is `E=60`, `K=4`, `G=128`, capacity factor 2, hence
`U=floor(2*128*4/60)=17`. Cheddar's current Stage-2 layout has only 16 rank
rows and cannot yet run that full encrypted configuration. E64/U16 has the same
CMP call counts and may be used as a disclosed CMP-latency proxy, but it is not
an E60/U17 full-routing correctness result.
