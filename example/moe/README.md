# Cheddar MoE examples

This directory ports the matrix-routing path from
`ckks-framework/he-modules/example/moe` to Cheddar-native operations.

The initial baseline intentionally supports the paper configuration only:

- polynomial degree: `2^16` (`32768` CKKS slots)
- sequence length: `128`
- experts: `8`
- top-k: `2`
- capacity factor: `2`
- Stage 2 token block: `64`

The ciphertext layouts and the `15 -> 15 -> 27` composite sign polynomial are
kept consistent with the source implementation. Cheddar `LinearTransform`,
`EvalPoly`, and `BootContext` provide the backend operations. Transform
construction, plaintext encoding, and evaluation-key generation happen in
`RoutingEngine::Prepare()` and are excluded from the core evaluation timer.

The implementation is organized by responsibility:

- `common/`: shared CKKS helpers (`utils`) and the `Word` layout type.
- `routing/`: MoE layouts, masks, thresholds, the reusable `15 -> 15 -> 27`
  composite-sign wrapper, two-stage routing, the `routing_matrix` executable,
  and routing debug tools.
- `dispatch/`: naive, rotation-accumulation, and CCMM dispatch implementations,
  the `dispatch_matrix` executable, and dispatch debug tools.
- `combine/`: naive, rotation-accumulation, dense, and CCMM combine
  implementations plus the `combine_matrix` executable and its debug tool.

The three executables retain their existing target names and build output paths:

```text
build/example/moe/routing_matrix
build/example/moe/dispatch_matrix
build/example/moe/combine_matrix
```

Configure and build for an A100 with at most 32 build jobs:

```bash
cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=80 \
  -DUSE_GMP=ON \
  -DBUILD_UNITTEST=OFF \
  -DBUILD_MOE_EXAMPLE=ON
cmake --build build --target routing_matrix -j32
```

Build the dispatch or combine example by selecting its target instead:

```bash
cmake --build build --target dispatch_matrix -j32
cmake --build build --target combine_matrix -j32
```

The layout-only check does not create a CUDA context:

```bash
CUDA_VISIBLE_DEVICES='' ./build/example/moe/routing_matrix --check-layout
```

Run the encrypted routing and plaintext-reference verification only on an idle
GPU:

```bash
CUDA_VISIBLE_DEVICES=<idle-gpu> ./build/example/moe/routing_matrix
```

The debug helpers are colocated with their implementation:

```bash
python3 example/moe/routing/analyze_sign_precision.py ...
python3 example/moe/dispatch/analyze_dispatch_debug.py ...
python3 example/moe/combine/analyze_combine_debug.py ...
bash example/moe/routing/compare_routing_debug.sh ORIGINAL_DEBUG_DIR CHEDDAR_DEBUG_DIR
```
