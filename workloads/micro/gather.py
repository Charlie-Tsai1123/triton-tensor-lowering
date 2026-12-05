import triton
import triton.language as tl

from emit_ttir import emit_ttir


@triton.jit
def gather_kernel(
    index_ptr,
    x_ptr,
    out_ptr,
    BLOCK: tl.constexpr,
):
    offsets = tl.arange(0, BLOCK)

    # Structured:
    # index_ptr + [0, 1, 2, 3, ...]
    indices = tl.load(index_ptr + offsets)

    # Unstructured:
    # x_ptr + indices
    #
    # indices is runtime data
    # eg. [3, 91, 7, 200, ...]
    values = tl.load(x_ptr + indices)

    # Structured:
    # out_ptr + [0, 1, 2, 3, ...]
    tl.store(out_ptr + offsets, values)


if __name__ == "__main__":
    signature = {
        "index_ptr": "*i32",
        "x_ptr": "*fp32",
        "out_ptr": "*fp32",
        "BLOCK": "constexpr",
    }

    constexprs = {
        "BLOCK": 128,
    }

    emit_ttir(
        gather_kernel,
        signature,
        constexprs,
        "../../dumps/micro/gather.ttir",
    )