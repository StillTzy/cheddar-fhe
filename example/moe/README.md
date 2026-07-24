# Cheddar MoE routing_matrix baseline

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

The implementation is split by responsibility:

- `utils.{h,cpp}`: Cheddar level, rescale, rotation, plaintext, and prepared
  linear-transform helpers with no MoE-specific semantics.
- `composite_sign.{h,cpp}`: reusable `15 -> 15 -> 27` composite sign wrapper.
- `routing.{h,cpp}`: MoE layouts, masks, thresholds, and two-stage routing.
- `routing_matrix.cpp`: executable setup and plaintext-reference verification.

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

The layout-only check does not create a CUDA context:

```bash
CUDA_VISIBLE_DEVICES='' ./build/example/moe/routing_matrix --check-layout
```

Run the encrypted routing and plaintext-reference verification only on an idle
GPU:

```bash
CUDA_VISIBLE_DEVICES=<idle-gpu> ./build/example/moe/routing_matrix
```
