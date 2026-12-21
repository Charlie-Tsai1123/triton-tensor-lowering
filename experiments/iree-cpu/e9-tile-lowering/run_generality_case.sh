#!/usr/bin/env bash

set -euo pipefail

cd "$(dirname "$0")"

CASE="$1"
DATA="$(realpath "$2")"
BM="$3"
BN="$4"
BK="$5"

ROOT="$HOME/workspace/triton-iree-study"

IREE="$ROOT/.venv-iree/bin"
TRITON_PY="$ROOT/.venv-triton-cpu/bin/python"

SHARED_OPT="$HOME/workspace/triton-tensor-lowering/triton/build/cmake.linux-x86_64-cpython-3.14/third_party/triton_shared/tools/triton-shared-opt/triton-shared-opt"

KERNEL_DIR="$ROOT/e7-scaled-gemm/diagnose_scale_load"

CPU8=$(lscpu -p=CPU,CORE,SOCKET | \
    awk -F, '!/^#/ && !seen[$2 FS $3]++ {print $1}' | \
    paste -sd, -)

OUT="generality/$CASE"

mkdir -p "$OUT"
rm -f "$OUT/model.vmfb" "$OUT/result.npy"

echo "=== 1. Capture: $CASE ==="

TRITON_DEFAULT_BACKEND=cpu \
OMP_NUM_THREADS=8 \
OMP_DYNAMIC=FALSE \
timeout -k 5s 120s \
taskset -c "$CPU8" \
"$TRITON_PY" capture_scaled_launch.py \
    --data "$DATA" \
    --kernel-dir "$KERNEL_DIR" \
    --bm "$BM" \
    --bn "$BN" \
    --bk "$BK" \
    --output "$OUT"

echo "=== 2. Automatic annotation ==="

python3 annotate_captured_ttir.py \
    "$OUT/captured.ttir" \
    "$OUT/launch.json" \
    --nonnull-name bias_ptr \
    -o "$OUT/annotated.ttir" \
    --report "$OUT/annotation_report.json"

NONNULL_ARG=$(python3 -c \
    'import json,sys; print(json.load(open(sys.argv[1]))["nonnull_arg"])' \
    "$OUT/annotation_report.json")

echo "=== 3. Triton Shared ==="

"$SHARED_OPT" \
    "$OUT/annotated.ttir" \
    --triton-to-structured \
    --verify-each \
    -o "$OUT/01_structured.mlir"

"$SHARED_OPT" \
    "$OUT/01_structured.mlir" \
    --canonicalize \
    --cse \
    -o "$OUT/02_midopt.mlir"

"$SHARED_OPT" \
    "$OUT/02_midopt.mlir" \
    --triton-to-unstructured \
    --verify-each \
    -o "$OUT/03_unstructured.mlir"

"$SHARED_OPT" \
    "$OUT/03_unstructured.mlir" \
    --triton-arith-to-linalg="pids-to-func-args=false tt-to-func-func=false" \
    --verify-each \
    -o "$OUT/04_linalg.mlir"

echo "=== 4. Our C++ Passes ==="

"$SHARED_OPT" \
    "$OUT/04_linalg.mlir" \
    --tile-access-analysis="nonnull-arg=$NONNULL_ARG rewrite-tile=true" \
    --canonicalize \
    --cse \
    --tile-int-accumulation \
    --remove-dead-values \
    --canonicalize \
    --cse \
    --verify-each \
    -o "$OUT/05_tile.mlir"

echo "=== 5. IREE Flow Adapter ==="

"$IREE/python" tile_to_iree.py \
    "$OUT/05_tile.mlir" \
    --entry scaled_mm \
    -o "$OUT/06_flow.mlir"

echo "=== 6. IREE Compilation ==="

timeout -k 5s 120s \
"$IREE/iree-compile" \
    "$OUT/06_flow.mlir" \
    --iree-hal-target-backends=llvm-cpu \
    --iree-llvmcpu-target-cpu=host \
    --iree-opt-level=O2 \
    --iree-opt-data-tiling=false \
    --iree-llvmcpu-disable-distribution=true \
    -o "$OUT/model.vmfb"

echo "=== 7. IREE Execution ==="

timeout 60s \
taskset -c "$CPU8" \
"$IREE/iree-run-module" \
    --module="$OUT/model.vmfb" \
    --device=local-task \
    --task_topology_group_count=8 \
    --function=scaled_mm \
    --input="@$DATA/i8_A.npy" \
    --input="@$DATA/i8_B.npy" \
    --input="@$DATA/i8_SA.npy" \
    --input="@$DATA/i8_SB.npy" \
    --input="@$DATA/i8_Bias.npy" \
    --output="@$OUT/result.npy"

echo "=== 8. Numerical Correctness ==="

"$IREE/python" - "$DATA" "$OUT" <<'PY'
import sys
from pathlib import Path
import numpy as np

data = Path(sys.argv[1])
outdir = Path(sys.argv[2])

ref = np.load(data / "i8_Ref.npy")
out = np.load(outdir / "result.npy")

assert ref.shape == out.shape
assert ref.dtype == out.dtype

err = np.abs(ref - out)

correct = np.allclose(out, ref, rtol=1e-4, atol=1e-4)

print("Output shape:", out.shape)
print("Output dtype:", out.dtype)
print("Max error:", err.max())
print("Mean error:", err.mean())
print("Correct:", correct)

assert correct
PY

echo "PASS: $CASE"
