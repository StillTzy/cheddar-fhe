# FHE-MoE Artifact on Cheddar

This checkout contains the Cheddar FHE backend and the MoE routing, sparse
execution, and expert code used by the artifact.

## Changes since paper submission

- Added experiments for Qwen3-30B-A3B.
- Fixed the main-result script to select the baseline configuration used in the paper's reported results.

## Requirements

- NVIDIA GPU (Pascal or later) with at least 16 GB of DRAM
- CUDA 11.8 or later
- CMake 3.24 or later
- Ubuntu build tools and `libgmp-dev`

Install the Ubuntu dependencies with:

```bash
sudo apt update
sudo apt install -y build-essential libgmp-dev
```

## Build

Configure and build the Cheddar library and MoE examples:

```bash
cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=80 \
  -DUSE_GMP=ON \
  -DBUILD_UNITTEST=OFF \
  -DBUILD_MOE_EXAMPLE=ON \
  -DMOE_WORD_BITS=32
cmake --build build -j32
```

Useful CMake options are:

| Option | Values | Description |
| --- | --- | --- |
| `CMAKE_BUILD_TYPE` | `Release`, `Debug`, `RelWithDebInfo` | Build configuration |
| `CMAKE_CUDA_ARCHITECTURES` | GPU architecture, e.g. `80` | CUDA target |
| `USE_GMP` | `ON`, `OFF` | Use GMP for high-precision arithmetic |
| `BUILD_UNITTEST` | `ON`, `OFF` | Build unit tests |
| `BUILD_MOE_EXAMPLE` | `ON`, `OFF` | Build the MoE examples |
| `MOE_WORD_BITS` | `32`, `64` | MoE arithmetic width |

## Run

For a CPU-only check of the paper's plaintext protocol, run
`python3 example/moe/test/verify_plaintext.py`. The
[MoE README](example/moe/README.md#plaintext-correctness-verification) describes
the cases and reference checks.

The main MoE executables are:

```text
build/example/moe/test_softmax
build/example/moe/test_routing
build/example/moe/test_routing_bitonic
build/example/moe/test_routing_ranking_independent
build/example/moe/test_dispatch
build/example/moe/test_combine
build/example/moe/test_expert
build/example/moe/test_expert_pipeline
```

Build selected targets with:

```bash
cmake --build build --target test_softmax test_routing test_dispatch test_combine -j32
```

Run layout-only checks without creating a CUDA context:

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

For encrypted correctness checks on an idle GPU, replace `<idle-gpu>` with the
visible GPU index:

```bash
CUDA_VISIBLE_DEVICES=<idle-gpu> ./build/example/moe/test_routing
CUDA_VISIBLE_DEVICES=<idle-gpu> ./build/example/moe/test_routing_bitonic
CUDA_VISIBLE_DEVICES=<idle-gpu> ./build/example/moe/test_routing_ranking_independent
CUDA_VISIBLE_DEVICES=<idle-gpu> ./build/example/moe/test_dispatch
CUDA_VISIBLE_DEVICES=<idle-gpu> ./build/example/moe/test_combine
CUDA_VISIBLE_DEVICES=<idle-gpu> ./build/example/moe/test_expert_pipeline --warmup 1 --runs 5
```

Additional MoE command examples and precision-search commands are documented in
[`example/moe/README.md`](example/moe/README.md) and
[`example/moe/routing/search/README.md`](example/moe/routing/search/README.md).

## Code Layout

The paper-specific code is organized as follows:

- `example/moe/common/`: shared MoE layout types and helpers.
- `example/moe/routing/`: gate and softmax frontend (`routing_frontend.*`, `softmax.*`), cube routing (`routing.*`), comparison-reuse routing, bitonic routing, ranking-independent routing, and routing search tools.
- `example/moe/dispatch/`: naive and Shared-Operand CCMM Dispatch implementations (`dispatch*.cpp`, `dispatch*.h`).
- `example/moe/combine/`: naive, dense, and Shared-Operand CCMM Combine implementations (`combine*.cpp`, `combine*.h`).
- `example/moe/expert/`: expert packing, streaming PCMM, GELU/SwiGLU FFNs, and expert integration code (`expert.*`, `gelu.*`, `swiglu.*`).
- `example/moe/test/`: routing, Dispatch, Combine, Expert, and end-to-end test and benchmark entry points.
- `include/`, `src/`, and `parameters/`: Cheddar FHE primitives, CUDA kernels, extensions, and CKKS parameter sets used by the MoE code.
