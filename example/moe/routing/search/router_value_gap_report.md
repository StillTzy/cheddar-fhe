# Qwen Router Value-Gap Analysis

## Result

The captured router values contain exact ties. The literal minimum difference
is therefore `0` before and after Softmax. This is expected: the gate matmul was
run in bfloat16 and then converted to float32, while Softmax preserves equal
inputs as equal outputs.

The smallest strictly positive gaps are:

| Stage | Compared values | Positive minimum | Exact ties / comparisons |
|:---|:---|---:|---:|
| Gate output, before Softmax | Adjacent values among all 60 experts for one token | `9.765625e-04` | 51,651,452 / 224,203,776 |
| Gate output, before Softmax | Adjacent values inside the selected top-4 | `9.765625e-04` | 277,017 / 11,400,192 |
| Gate output, before Softmax | Top-k boundary, fourth minus fifth | `7.812500e-03` | 199,069 / 3,800,064 |
| Softmax output | Adjacent values among all 60 experts for one token | `1.250553396e-06` | 51,651,452 / 224,203,776 |
| Softmax output | Adjacent values inside the selected top-4 | `1.320978627e-04` | 277,017 / 11,400,192 |
| Softmax output | Top-k boundary, fourth minus fifth | `1.282040030e-04` | 199,069 / 3,800,064 |

The top-k boundary is the gap that decides whether an expert enters top-k.
The selected-adjacent metric instead compares the three adjacent pairs among
the four selected values. As a supplementary range measure, the smallest
strictly positive `top1 - top4` span is `1.5625e-02` before Softmax and
`3.359857947e-04` after Softmax. Its literal minimum is also `0` (709 tied
top-4 sets out of 3,800,064 token-layer rows).

The smallest positive post-Softmax top-k boundary was found at WinoGrande,
layer 18, token position 15. Expert 31 had `0.008141146041452885`, and expert 9
had `0.008269350044429302`, a difference of `0.00012820400297641754`.

## Provenance

- Model: `Qwen/Qwen1.5-MoE-A2.7B`.
- Checkpoint revision: `1a758c50ecb6350748b9ce0a99d2352fd9fc11c9`.
- Router: 24 layers, 60 experts, top-k 4.
- Trace: 1,237 complete G128 groups, or 158,336 tokens and 3,800,064
  token-layer rows.
- Trace SHA256:
  `0015d6d013a5d79ef6403364d66be267d8ea72cbda0de724bf3f50dd16a79ce5`.
- Captured values: `layer.mlp.gate` output converted from the bfloat16 gate
  matmul to float32, plus float32 Softmax over all 60 experts.
- Incomplete groups: discarded, so padding does not create artificial zero
  ties in this analysis.

The source trace metadata is schema 1. It groups complete G128 blocks within
dataset/search-split streams; it is not the later question-local schema-2
protocol. The raw trace remains ignored by Git because it is approximately
1.1 GB. The committed JSON contains the key derived minima and the location of
the smallest positive post-Softmax top-k boundary.

The hook does not capture the MoE block hidden-state input. In this repository,
"input to routing" means the gate output immediately before Softmax, stored as
`logits_pre_softmax`; the second stage is stored as `scores_post_softmax`.

## Reproduction

From the repository root, with the ignored trace present:

```bash
python3 example/moe/routing/search/analyze_router_value_gaps.py \
  example/moe/routing/search/real_traces/qwen1.5-moe-a2.7b_n768_complete \
  > example/moe/routing/search/router_value_gap_results.json
```

The analyzer compares expert values only within the same token. It uses stable
sorting for deterministic expert attribution, reports exact-tie counts, and
separately reports the smallest strictly positive gap so bfloat16 ties do not
hide the nonzero resolution requirement.
