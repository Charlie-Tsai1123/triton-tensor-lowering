import time
import statistics
from pathlib import Path

import numpy as np
import torch
import triton
import triton.language as tl

triton.runtime.driver.set_active_to_cpu()


@triton.jit
def softmax_kernel(
    X, Y,
    M: tl.constexpr,
    N: tl.constexpr,
    BR: tl.constexpr,
    BC: tl.constexpr,
):
    rows = tl.program_id(0) * BR + tl.arange(0, BR)
    cols = tl.arange(0, BC)

    offsets = rows[:, None] * N + cols[None, :]

    mask = (
        (rows[:, None] < M)
        & (cols[None, :] < N)
    )

    x = tl.load(
        X + offsets,
        mask=mask,
        other=-float("inf"),
    )

    m = tl.max(x, axis=1)
    e = tl.exp(x - m[:, None])
    s = tl.sum(e, axis=1)

    y = e / s[:, None]

    tl.store(Y + offsets, y, mask=mask)


torch.set_num_threads(8)
torch.manual_seed(42)

for M, N in [(1024, 1024), (1024, 4096)]:
    print(f"\n=== Shape {M} x {N} ===")

    x = torch.randn(M, N, dtype=torch.float32)
    y = torch.empty_like(x)
    ref = torch.softmax(x, dim=-1)

    np.save(f"X_{M}_{N}.npy", x.numpy())
    np.save(f"Ref_{M}_{N}.npy", ref.numpy())

    for br in [1, 4, 16, 32]:
        bc = triton.next_power_of_2(N)
        grid = (triton.cdiv(M, br),)

        def run():
            return softmax_kernel[grid](
                x, y, M, N, br, bc,
                num_cpu_threads=8,
            )

        try:
            compiled = run()

            for _ in range(5):
                run()

            times = []

            for _ in range(30):
                start = time.perf_counter()
                run()
                times.append(
                    (time.perf_counter() - start) * 1000
                )

            correct = torch.allclose(
                y, ref, rtol=1e-4, atol=1e-6
            )

            print(
                f"BR={br:3d} BC={bc:4d} "
                f"Grid={grid[0]:4d} "
                f"Latency={statistics.median(times):.4f} ms "
                f"Correct={correct}",
                flush=True,
            )

            if br == 1:
                print("IR stages:", list(compiled.asm.keys()))

                for stage in ["ttir", "ttcir", "tttcir", "llir"]:
                    if stage in compiled.asm:
                        Path(
                            f"softmax_{M}_{N}.{stage}"
                        ).write_text(compiled.asm[stage])

        except Exception as e:
            print(
                f"BR={br} FAILED: {type(e).__name__}: {e}",
                flush=True,
            )
