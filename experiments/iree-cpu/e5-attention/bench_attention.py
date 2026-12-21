import time
import statistics
from pathlib import Path

import numpy as np
import torch
import triton
import triton.language as tl

triton.runtime.driver.set_active_to_cpu()


@triton.jit
def attention_kernel(
    Q, K, V, O,
    N: tl.constexpr,
    D: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    SCALE: tl.constexpr,
):
    pid = tl.program_id(0)

    rm = pid * BM + tl.arange(0, BM)
    rn = tl.arange(0, BN)
    rd = tl.arange(0, D)

    q = tl.load(
        Q + rm[:, None] * D + rd[None, :]
    )

    m = tl.full((BM,), -float("inf"), tl.float32)
    l = tl.zeros((BM,), tl.float32)
    acc = tl.zeros((BM, D), tl.float32)

    for start in range(N // BN):
        kv = start * BN + rn

        k = tl.load(
            K + kv[:, None] * D + rd[None, :]
        )
        v = tl.load(
            V + kv[:, None] * D + rd[None, :]
        )

        scores = tl.dot(
            q, tl.trans(k),
            input_precision="ieee",
        ) * SCALE

        m_new = tl.maximum(
            m, tl.max(scores, axis=1)
        )

        alpha = tl.exp(m - m_new)

        p = tl.exp(scores - m_new[:, None])

        l = l * alpha + tl.sum(p, axis=1)

        acc = tl.dot(
            p, v, acc * alpha[:, None],
            input_precision="ieee",
        )

        m = m_new

    out = acc / l[:, None]

    tl.store(
        O + rm[:, None] * D + rd[None, :],
        out,
    )


torch.set_num_threads(8)
torch.manual_seed(42)

N, D = 1024, 64
scale = D ** -0.5

q = torch.randn(1, N, D)
k = torch.randn(1, N, D)
v = torch.randn(1, N, D)
out = torch.empty_like(q)

ref = (
    torch.softmax(
        (q.double() @ k.double().transpose(-1, -2))
        * scale,
        dim=-1,
    ) @ v.double()
).float()

for name, x in [
    ("Q", q), ("K", k),
    ("V", v), ("Ref", ref),
]:
    np.save(f"{name}.npy", x.numpy())

BM, BN = 32, 32

def run():
    return attention_kernel[(N // BM,)](
        q, k, v, out,
        N, D, BM, BN, scale,
        num_cpu_threads=8,
    )

print("Starting first compilation...", flush=True)

start = time.perf_counter()
compiled = run()

print("First call:",
      time.perf_counter() - start, "seconds")

print("Max error:",
      (out - ref).abs().max().item())

print("Correct:", torch.allclose(
    out, ref, rtol=1e-4, atol=1e-5
))

for _ in range(5):
    run()

times = []

for _ in range(20):
    start = time.perf_counter()
    run()
    times.append(
        (time.perf_counter() - start) * 1000
    )

print("Median latency:",
      statistics.median(times), "ms")

for stage in ["ttir", "ttcir", "llir"]:
    if stage in compiled.asm:
        Path(f"attention.{stage}").write_text(
            compiled.asm[stage]
        )
