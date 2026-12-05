import torch
import triton
import triton.language as tl


@triton.jit
def vector_add_kernel(
    x_ptr,
    y_ptr,
    out_ptr,
    BLOCK: tl.constexpr,
):
    offsets = tl.arange(0, BLOCK)

    x = tl.load(x_ptr + offsets)
    y = tl.load(y_ptr + offsets)

    out = x + y

    tl.store(out_ptr + offsets, out)


def main():
    N = 128

    x = torch.randn(N, device="cuda", dtype=torch.float32)
    y = torch.randn(N, device="cuda", dtype=torch.float32)
    out = torch.empty_like(x)

    # 故意只 launch 一個 Triton program。
    vector_add_kernel[(1,)](
        x,
        y,
        out,
        BLOCK=N,
    )

    torch.cuda.synchronize()

    ref = x + y
    torch.testing.assert_close(out, ref)

    print("N =", N)
    print("grid = (1,)")
    print("BLOCK =", N)
    print("correctness: PASS")


if __name__ == "__main__":
    main()