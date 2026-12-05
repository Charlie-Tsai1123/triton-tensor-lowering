import torch
import triton
import triton.language as tl


@triton.jit
def tile_2d_add_kernel(
    x_ptr,
    out_ptr,
    N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    offsets = offs_m[:, None] * N + offs_n[None, :]

    x = tl.load(x_ptr + offsets)
    y = x + 1.0
    tl.store(out_ptr + offsets, y)


def main():
    M = 4
    N = 8

    BLOCK_M = 2
    BLOCK_N = 4

    x = torch.randn(
        (M, N),
        device="cuda",
        dtype=torch.float32,
    )

    out = torch.empty_like(x)

    grid = (
        M // BLOCK_M,
        N // BLOCK_N,
    )

    tile_2d_add_kernel[grid](
        x,
        out,
        N=N,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
    )

    torch.cuda.synchronize()

    torch.testing.assert_close(
        out,
        x + 1.0,
    )

    print("shape =", tuple(x.shape))
    print("stride =", tuple(x.stride()))
    print("grid =", grid)
    print("correctness: PASS")


if __name__ == "__main__":
    main()
