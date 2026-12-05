import torch
import triton
import triton.language as tl


@triton.jit
def pid_block_add_kernel(
    x_ptr,
    out_ptr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)

    offsets = pid * BLOCK + tl.arange(0, BLOCK)

    x = tl.load(x_ptr + offsets)

    y = x + 1.0

    tl.store(out_ptr + offsets, y)


def main():
    N = 256
    BLOCK = 128

    x = torch.randn(
        N,
        device="cuda",
        dtype=torch.float32,
    )

    out = torch.empty_like(x)

    pid_block_add_kernel[(2,)](
        x,
        out,
        BLOCK=BLOCK,
    )

    torch.cuda.synchronize()

    torch.testing.assert_close(
        out,
        x + 1.0,
    )

    print("N =", N)
    print("BLOCK =", BLOCK)
    print("grid = (2,)")
    print("pid 0 -> [0, 128)")
    print("pid 1 -> [128, 256)")
    print("correctness: PASS")


if __name__ == "__main__":
    main()