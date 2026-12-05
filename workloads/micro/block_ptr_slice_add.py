import torch
import triton
import triton.language as tl


@triton.jit
def block_ptr_slice_add_kernel(
    x_ptr,
    y_ptr,
    out_ptr,
    N: tl.constexpr,
    OFFSET: tl.constexpr,
    BLOCK: tl.constexpr,
):
    x_block = tl.make_block_ptr(
        base=x_ptr,
        shape=(N,),
        strides=(1,),
        offsets=(OFFSET,),
        block_shape=(BLOCK,),
        order=(0,),
    )

    y_block = tl.make_block_ptr(
        base=y_ptr,
        shape=(N,),
        strides=(1,),
        offsets=(OFFSET,),
        block_shape=(BLOCK,),
        order=(0,),
    )

    out_block = tl.make_block_ptr(
        base=out_ptr,
        shape=(N,),
        strides=(1,),
        offsets=(OFFSET,),
        block_shape=(BLOCK,),
        order=(0,),
    )

    x = tl.load(x_block)
    y = tl.load(y_block)

    tl.store(out_block, x + y)


def main():
    N = 256
    OFFSET = 128
    BLOCK = 128

    x = torch.randn(N, device="cuda", dtype=torch.float32)
    y = torch.randn(N, device="cuda", dtype=torch.float32)
    out = torch.zeros(N, device="cuda", dtype=torch.float32)

    block_ptr_slice_add_kernel[(1,)](
        x,
        y,
        out,
        N=N,
        OFFSET=OFFSET,
        BLOCK=BLOCK,
    )

    torch.cuda.synchronize()

    torch.testing.assert_close(
        out[OFFSET:OFFSET + BLOCK],
        x[OFFSET:OFFSET + BLOCK] + y[OFFSET:OFFSET + BLOCK],
    )

    torch.testing.assert_close(
        out[:OFFSET],
        torch.zeros_like(out[:OFFSET]),
    )

    print("N =", N)
    print("OFFSET =", OFFSET)
    print("BLOCK =", BLOCK)
    print("correctness: PASS")


if __name__ == "__main__":
    main()