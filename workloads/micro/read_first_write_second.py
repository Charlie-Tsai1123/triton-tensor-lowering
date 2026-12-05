import torch
import triton
import triton.language as tl


@triton.jit
def read_first_write_second_kernel(
    x_ptr,
    BLOCK: tl.constexpr,
):
    offsets = tl.arange(0, BLOCK)

    x = tl.load(x_ptr + offsets)

    result = x + 1.0

    tl.store(
        x_ptr + BLOCK + offsets,
        result,
    )


def main():
    N = 256
    BLOCK = 128

    x = torch.randn(
        N,
        device="cuda",
        dtype=torch.float32,
    )

    original = x.clone()

    read_first_write_second_kernel[(1,)](
        x,
        BLOCK=BLOCK,
    )

    torch.cuda.synchronize()

    # First half must remain unchanged.
    torch.testing.assert_close(
        x[:BLOCK],
        original[:BLOCK],
    )

    # Second half receives data read from first half.
    torch.testing.assert_close(
        x[BLOCK:],
        original[:BLOCK] + 1.0,
    )

    print("N =", N)
    print("BLOCK =", BLOCK)
    print("read  = [0, 128)")
    print("write = [128, 256)")
    print("correctness: PASS")


if __name__ == "__main__":
    main()