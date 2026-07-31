# Routing CMP Precision Search

This directory contains the version-controlled implementation for the MoE
routing comparison-precision study. Generated CSV/JSON results and the research
reports remain under:

```text
artifacts/cmp_precision_search/
```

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
