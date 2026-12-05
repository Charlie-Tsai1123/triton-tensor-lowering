import triton
import triton.language as tl

from emit_ttir import emit_ttir


@triton.jit
def vector_add(
    x_ptr,
    y_ptr,
    out_ptr,
    BLOCK: tl.constexpr,
):
    offsets = tl.arange(0, BLOCK)

    x = tl.load(x_ptr + offsets)
    y = tl.load(y_ptr + offsets)

    z = x + y

    tl.store(out_ptr + offsets, z)


if __name__ == "__main__":
    signature = {
        "x_ptr": "*fp32",
        "y_ptr": "*fp32",
        "out_ptr": "*fp32",
        "BLOCK": "constexpr",
    }

    constexprs = {
        "BLOCK": 128,
    }

    emit_ttir(
        vector_add,
        signature,
        constexprs,
        "../../dumps/micro/vector_add.ttir",
    )