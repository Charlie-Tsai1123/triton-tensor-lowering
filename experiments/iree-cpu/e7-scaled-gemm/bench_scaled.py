import sys
import time
import statistics
from pathlib import Path

import numpy as np
import torch
import triton
import triton.language as tl

from vllm_scaled_kernel import scaled_mm_kernel

triton.runtime.driver.set_active_to_cpu()

torch.set_num_threads(8)
torch.manual_seed(42)

dtype, bm, bn, bk = sys.argv[1:]
bm, bn, bk = map(int, (bm, bn, bk))

M = N = K = 1024

if dtype == "i8":
    a = torch.randint(-8, 8, (M, K), dtype=torch.int8)
    b = torch.randint(-8, 8, (K, N), dtype=torch.int8)
    acc_dtype = tl.int32
else:
    a = torch.randn(M, K)
    b = torch.randn(K, N)
    acc_dtype = tl.float32

sa = torch.rand(M) * 0.1 + 0.01
sb = torch.rand(N) * 0.1 + 0.01
bias = torch.randn(N)

c = torch.empty((M, N), dtype=torch.float32)

# High-precision reference.
ref = (a.double() @ b.double()).float()
ref = sa[:, None] * ref
ref = sb[None, :] * ref
ref = ref + bias

for name, value in [
    ("A", a), ("B", b),
    ("SA", sa), ("SB", sb),
    ("Bias", bias), ("Ref", ref),
]:
    np.save(f"{dtype}_{name}.npy", value.numpy())

grid = (
    triton.cdiv(M, bm) * triton.cdiv(N, bn),
)

def run():
    return scaled_mm_kernel[grid](
        a, b, sa, sb, c, bias,
        M, N, K,
        *a.stride(),
        *b.stride(),
        *c.stride(),
        acc_dtype,
        BLOCK_SIZE_M=bm,
        BLOCK_SIZE_N=bn,
        BLOCK_SIZE_K=bk,
        BLOCK_SIZE_SCALE_A=bm,
        BLOCK_SIZE_SCALE_B=bn,
        USE_TD=False,
        B_T=False,
        num_cpu_threads=8,
    )

print(f"=== {dtype}: {bm}x{bn}x{bk} ===", flush=True)
print("Grid:", grid, flush=True)
print("Starting first compilation...", flush=True)

start = time.perf_counter()
compiled = run()
print("First call:", time.perf_counter() - start, "s")

correct = torch.allclose(c, ref, rtol=1e-4, atol=1e-4)

print("Max error:", (c - ref).abs().max().item())
print("Correct:", correct)

if not correct:
    raise SystemExit(1)

for _ in range(5):
    run()

times = []

for _ in range(20):
    start = time.perf_counter()
    run()
    times.append((time.perf_counter() - start) * 1000)

print("Median latency:", statistics.median(times), "ms")

Path(
    f"scaled_{dtype}_{bm}_{bn}_{bk}.ttir"
).write_text(compiled.asm["ttir"])
