# Cheddar MoE examples

This directory ports the encrypted MoE path from
`ckks-framework/he-modules/example/moe` to Cheddar-native operations.

The reusable components currently cover:

- Gate, grouped HE_EXP1/Goldschmidt Softmax, and Stage-1 cube handoff;
- comparison-reuse, Bitonic, and ranking-independent two-stage Routing,
  Dispatch, and weighted Combine;
- degree-127 GELU and SwiGLU Expert FFNs; and
- a final-decrypt-only Dispatch -> GELU Expert -> Combine integration test.

All encrypted examples use polynomial degree `2^16` (`32768` CKKS slots).
The default 64-bit build uses `parameters/bootparam_40_64bit.json`. A 32-bit
build uses `parameters/bootparam_40.json`, including its 25/30-bit-prime
rational-rescaling schedule. Logical model widths are planned through the
shared MoE layout, including the physical padding required by each method.

The ciphertext layouts and the `15 -> 15 -> 27` composite sign polynomial are
kept consistent with the source implementation. Cheddar `LinearTransform`,
`EvalPoly`, and `BootContext` provide the backend operations. Transform
construction, plaintext encoding, and evaluation-key generation happen in
`RoutingEngine::Prepare()` and are excluded from the core evaluation timer.

The implementation is organized by responsibility:

- `common/`: shared CKKS helpers (`utils`) and the `Word` layout type.
- `routing/`: MoE layouts, masks, thresholds, the reusable `15 -> 15 -> 27`
  composite-sign wrapper, Gate/Softmax frontend, three two-stage routing
  methods, and routing debug tools. The canonical routing names are
  `comparison-reuse`, `bitonic`, and `ranking-independent`.
- `dispatch/`: naive, rotation-accumulation, and CCMM dispatch implementations
  plus dispatch debug tools.
- `combine/`: naive, rotation-accumulation, dense, and CCMM combine
  implementations plus its debug tool.
- `expert/`: shared Expert packing and streaming PCMM, GELU and SwiGLU FFNs,
  and Expert log analysis.
- `test/`: all standalone MoE correctness and experiment entry points.

The main executables are:

```text
build/example/moe/test_routing
build/example/moe/test_routing_bitonic
build/example/moe/test_routing_ranking_independent
build/example/moe/test_softmax
build/example/moe/test_dispatch
build/example/moe/test_combine
build/example/moe/test_expert
build/example/moe/test_expert_pipeline
```

Configure and build for an A100 with at most 32 build jobs:

```bash
cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=80 \
  -DUSE_GMP=ON \
  -DBUILD_UNITTEST=OFF \
  -DBUILD_MOE_EXAMPLE=ON
cmake --build build --target test_softmax test_expert test_expert_pipeline -j32
```

To build the MoE targets on Cheddar's 32-bit RNS path, use a separate build
directory so 32-bit and 64-bit binaries cannot be confused:

```bash
cmake -S . -B build-moe32 \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=80 \
  -DUSE_GMP=ON \
  -DBUILD_UNITTEST=OFF \
  -DBUILD_MOE_EXAMPLE=ON \
  -DMOE_WORD_BITS=32
cmake --build build-moe32 --target test_softmax test_routing -j32
```

`MOE_WORD_BITS` defaults to `64` for compatibility with the migrated
implementation and existing experiment runners. Changing only `--parameters`
does not change the arithmetic width; select `MOE_WORD_BITS` at configure time
and use the matching parameter file.

Build the dispatch or combine example by selecting its target instead:

```bash
cmake --build build --target test_dispatch -j32
cmake --build build --target test_combine -j32
```

Layout-only checks do not create a CUDA context:

```bash
CUDA_VISIBLE_DEVICES='' ./build/example/moe/test_routing --check-layout
CUDA_VISIBLE_DEVICES='' ./build/example/moe/test_routing_bitonic --check-layout
CUDA_VISIBLE_DEVICES='' ./build/example/moe/test_routing_ranking_independent --check-layout
CUDA_VISIBLE_DEVICES='' ./build/example/moe/test_softmax --check-layout
CUDA_VISIBLE_DEVICES='' ./build/example/moe/test_dispatch --check-layout
CUDA_VISIBLE_DEVICES='' ./build/example/moe/test_combine --check-layout
CUDA_VISIBLE_DEVICES='' ./build/example/moe/test_expert --check-layout
CUDA_VISIBLE_DEVICES='' ./build/example/moe/test_expert_pipeline --check-layout
```

Run the encrypted routing and plaintext-reference verification only on an idle
GPU:

```bash
CUDA_VISIBLE_DEVICES=<idle-gpu> ./build/example/moe/test_routing
CUDA_VISIBLE_DEVICES=<idle-gpu> ./build/example/moe/test_routing_bitonic
CUDA_VISIBLE_DEVICES=<idle-gpu> ./build/example/moe/test_routing_ranking_independent
CUDA_VISIBLE_DEVICES=<idle-gpu> ./build/example/moe/test_softmax --skip-routing
CUDA_VISIBLE_DEVICES=<idle-gpu> ./build/example/moe/test_expert --activation gelu
CUDA_VISIBLE_DEVICES=<idle-gpu> ./build/example/moe/test_expert_pipeline \
  --warmup 1 --runs 5
```

The Bitonic and ranking-independent executables use a deterministic separated
score fixture by default. It keeps every comparison above the CKKS
approximation/noise floor, so the executable is a strict layout and algorithm
correctness gate. The required `sequence_length=128, E=64, K=8` checks are:

```bash
CUDA_VISIBLE_DEVICES=<idle-gpu> ./build/example/moe/test_routing_bitonic \
  --sequence-length 128 --num-experts 64 --top-k 8
CUDA_VISIBLE_DEVICES=<idle-gpu> ./build/example/moe/test_routing_ranking_independent \
  --sequence-length 128 --num-experts 64 --top-k 8
```

Use `--random-scores` to run the seed-42 uniform-random precision case used by
the source-library comparison. That case intentionally includes near ties
below the CKKS approximation floor and reports their support errors rather
than treating them as layout failures. `--separated-scores` explicitly selects
the default strict fixture.

The debug helpers are colocated with their implementation:

```bash
python3 example/moe/routing/analyze_sign_precision.py ...
python3 example/moe/routing/analyze_softmax_debug.py SOFTMAX_LOG
python3 example/moe/dispatch/analyze_dispatch_debug.py ...
python3 example/moe/combine/analyze_combine_debug.py ...
python3 example/moe/expert/analyze_expert_debug.py EXPERT_LOG
bash example/moe/routing/compare_routing_debug.sh ORIGINAL_DEBUG_DIR CHEDDAR_DEBUG_DIR
```

Expert timing deliberately separates plaintext transform construction and
encoding (`*_prepare_ms`) from synchronized encrypted evaluation
(`core_ms`). Performance comparisons use the latter only. Cold-start and
program wall time remain useful deployment metrics, but are never presented as
online HE compute time.

The formal degree-127 activation polynomial is defined on `[-1, 1]`. Inputs
whose linear projections leave this interval are reported as correctness
failures; the harness does not clip, repair, decrypt/re-encrypt, or widen the
reference. GELU output reaches level 2 from the current Dispatch level-1
boundary and can feed non-fused Combine directly. SwiGLU currently reaches
level 1, one level below that Combine contract, so its full sparse integration
is intentionally reported as unsupported rather than levelled up.
