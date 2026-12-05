import triton
import triton.language as tl

from emit_ttir import emit_ttir


@triton.jit
def two_dim_gather_kernel(
    row_idx_ptr,
    col_idx_ptr,
    x_ptr,
    out_ptr,
    stride_xm,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)

    # Structured load #1
    rows = tl.load(row_idx_ptr + offs_m)

    # Structured load #2
    cols = tl.load(col_idx_ptr + offs_n)

    # Convert:
    #
    # rows: [M]
    # cols: [N]
    #
    # into:
    #
    # rows[:, None] -> [M, 1]
    # cols[None, :] -> [1, N]
    #
    rows_2d = tl.expand_dims(rows, 1)
    cols_2d = tl.expand_dims(cols, 0)

    # BOTH dimensions are selected using runtime-loaded indices.
    #
    # address[m, n] =
    #     x_ptr
    #     + rows[m] * stride_xm
    #     + cols[n]
    #
    x_offsets = rows_2d * stride_xm + cols_2d

    # Expected to require generic unstructured access.
    values = tl.load(x_ptr + x_offsets)

    # Regular output layout.
    out_m = tl.expand_dims(offs_m, 1)
    out_n = tl.expand_dims(offs_n, 0)

    out_offsets = out_m * BLOCK_N + out_n

    # Structured store.
    tl.store(out_ptr + out_offsets, values)


if __name__ == "__main__":
    signature = {
        "row_idx_ptr": "*i32",
        "col_idx_ptr": "*i32",
        "x_ptr": "*fp32",
        "out_ptr": "*fp32",
        "stride_xm": "i32",
        "BLOCK_M": "constexpr",
        "BLOCK_N": "constexpr",
    }

    constexprs = {
        "BLOCK_M": 8,
        "BLOCK_N": 8,
    }

    emit_ttir(
        two_dim_gather_kernel,
        signature,
        constexprs,
        "../../dumps/micro/two_dim_gather.ttir",
    )
