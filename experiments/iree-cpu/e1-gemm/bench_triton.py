import time
import statistics
import argparse

import numpy as np
import torch
import triton
import triton.language as tl

triton.runtime.driver.set_active_to_cpu()


@triton.jit
def matmul_kernel(
    A, B, C,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)

    acc = tl.zeros((BM, BN), dtype=tl.float32)

    for k in range(K // BK):
        kk = k * BK + rk

        a = tl.load(A + rm[:, None] * K + kk[None, :])
        b = tl.load(B + kk[:, None] * N + rn[None, :])

        acc = tl.dot(a, b, acc, input_precision="ieee")

    tl.store(C + rm[:, None] * N + rn[None, :], acc)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)

    M = N = K = 1024

    a = torch.from_numpy(np.load("A.npy"))
    b = torch.from_numpy(np.load("B.npy"))
    c = torch.empty((M, N), dtype=torch.float32)
    ref = np.load("C_ref.npy")

    configs = [
        (32, 64, 32),
        (32, 128, 32),
        (64, 64, 32),
        (64, 128, 32),
        (64, 64, 64),
        (128, 128, 32),
    ]

    results = []

    print("Threads:", args.threads)
    print("Target:", triton.runtime.driver.active.get_current_target())

    for bm, bn, bk in configs:
        grid = (M // bm, N // bn)

        def run():
            matmul_kernel[grid](
                a, b, c,
                M, N, K,
                bm, bn, bk,
                num_cpu_threads=args.threads,
            )

        # Compile and warm up.
        for _ in range(3):
            run()

        out = c.numpy()
        correct = np.allclose(out, ref, rtol=1e-4, atol=5e-4)
        error = np.max(np.abs(out - ref))

        times = []

        for _ in range(15):
            start = time.perf_counter()
            run()
            times.append((time.perf_counter() - start) * 1000)

        ms = statistics.median(times)
        gflops = 2 * M * N * K / (ms * 1e6)

        print(
            f"Tile=({bm:3},{bn:3},{bk:3}) "
            f"Latency={ms:8.3f} ms "
            f"GFLOPS={gflops:8.2f} "
            f"Error={error:.6f} "
            f"Correct={correct}",
            flush=True,
        )

        if correct:
            results.append((ms, bm, bn, bk))

    if results:
        print("BEST (ms, BM, BN, BK):", min(results))


if __name__ == "__main__":
    main()
