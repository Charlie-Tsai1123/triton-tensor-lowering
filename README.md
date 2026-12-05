# Triton Tensor Lowering

Recovering high-level tensor semantics from Triton GPU kernels
for potential deployment on CPU and NPU backends.

## Overview

This research explores translating Triton GPU kernels into
structured tensor operations through Triton-Shared and custom
MLIR lowering passes.

## Compiler Pipeline

PyTorch / TorchInductor
        |
        v
Triton TTIR
        |
        v
Triton-Shared
  - Triton-to-Structured
  - Triton-to-Unstructured
  - Triton-Arith-to-Linalg
        |
        v
Custom Tensor Lowering
  - Structured-to-Tensor
  - Unstructured-to-Tensor
  - Arg-to-Tensor
  - Whole-Grid-to-Tensor
        |
        v
Tensor / Linalg / SCF
        |
        v
Custom Tensor-to-StableHLO
        |
        v
StableHLO
        |
        v
LiteRT / CPU / NPU (ongoing research)

## Repository Structure

- `triton/`: Triton compiler (Git submodule)
- `triton_shared/`: Triton-Shared with custom lowering passes
- `stablehlo-src/`: StableHLO with custom conversion pass
- `scripts/`: Research and experiment scripts
- `workloads/`: Triton kernel workloads
- `examples/`: Representative intermediate MLIR examples

## Clone

Clone this repository together with its submodules:

    git clone --recurse-submodules \
      https://github.com/Charlie-Tsai1123/triton-tensor-lowering.git

For an existing clone:

    git submodule update --init --recursive

## Qwen Kernel 01

The `examples/qwen-kernel01/` directory contains intermediate
IR captured across the lowering pipeline.

A GPU index-based memory transformation is recovered as:

    tensor.expand_shape
           |
           v
    linalg.transpose
           |
           v
    tensor.collapse_shape

The corresponding StableHLO operations are:

    stablehlo.reshape
           |
           v
    stablehlo.transpose
           |
           v
    stablehlo.reshape

## Current Status

- Custom Triton-Shared lowering passes implemented
- Custom Tensor-to-StableHLO lowering pass implemented
- Qwen Kernel 01 IR lowering completed
- Representative intermediate IR saved
- Broader kernel coverage and backend integration remain ongoing

## Reproducibility

The submodules pin the source revisions used in this research.

Building requires compatible LLVM/MLIR, Triton, PyTorch, and
StableHLO environments.

Some experiment scripts currently contain machine-specific paths
and require adaptation before running on a fresh clone.
Model weights, build artifacts, caches, and Python virtual
environments are not included.

This repository currently preserves a research baseline rather
than a fully automated, one-command build.

## Replaying Qwen Kernel 01

The repository provides a replay script that lowers the saved
annotated TTIR into StableHLO without running the original
Qwen model or requiring a GPU.

### Prerequisites

- Python 3
- A compiled `triton-shared-opt` containing the custom passes
- A compiled `stablehlo-opt` containing `--v8-tensor-to-stablehlo`

### Run

```bash
python3 scripts/ir-trace/replay_qwen01_pipeline.py
```

If the optimizer binaries are not found automatically, specify
their paths explicitly:

```bash
export TRITON_SHARED_OPT=/path/to/triton-shared-opt
export STABLEHLO_OPT=/path/to/stablehlo-opt

python3 scripts/ir-trace/replay_qwen01_pipeline.py
```

The script produces nine intermediate MLIR files under
`results/qwen01-replay/`.

### Verify the output

Compare the generated StableHLO with the saved reference:

```bash
diff -u -B \
  examples/qwen-kernel01/09_stablehlo.mlir \
  results/qwen01-replay/09_stablehlo.mlir
```

This replay verifies the lowering pipeline on a saved kernel.
It does not independently verify runtime numerical equivalence.
