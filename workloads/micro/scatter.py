import triton
import triton.language as tl

from emit_ttir import emit_ttir


@triton.jit
def scatter_kernel(
    index_ptr,
    value_ptr,
    out_ptr,
    BLOCK: tl.constexpr,
):
    offsets = tl.arange(0, BLOCK)

    # Structured
    indices = tl.load(index_ptr + offsets)

    # Structured
    values = tl.load(value_ptr + offsets)

    # Unstructured
    tl.store(out_ptr + indices, values)


if __name__ == "__main__":
    signature = {
        "index_ptr": "*i32",
        "value_ptr": "*fp32",
        "out_ptr": "*fp32",
        "BLOCK": "constexpr",
    }

    constexprs = {
        "BLOCK": 128,
    }

    emit_ttir(
        scatter_kernel,
        signature,
        constexprs,
        "../../dumps/micro/scatter.ttir",
    )