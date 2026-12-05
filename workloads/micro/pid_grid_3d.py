import torch
import triton
import triton.language as tl


@triton.jit
def pid_grid_3d_kernel(
    x_ptr,
    out_ptr,
    BLOCK: tl.constexpr,
):
    pid_x = tl.program_id(0)
    pid_y = tl.program_id(1)
    pid_z = tl.program_id(2)

    grid_x = tl.num_programs(0)
    grid_y = tl.num_programs(1)
    grid_z = tl.num_programs(2)

    linear_pid = (
        pid_x
        + grid_x * (pid_y + grid_y * pid_z)
    )

    total_programs = grid_x * grid_y * grid_z

    offsets = (
        linear_pid * BLOCK
        + tl.arange(0, BLOCK)
    )

    x = tl.load(x_ptr + offsets)

    # Force all program_id / num_programs values
    # to remain semantically relevant.
    out = x + linear_pid + total_programs

    tl.store(out_ptr + offsets, out)


def main():
    GRID = (2, 2, 4)
    BLOCK = 8
    NUM_PROGRAMS = GRID[0] * GRID[1] * GRID[2]
    N = NUM_PROGRAMS * BLOCK

    x = torch.randn(
        N,
        device="cuda",
        dtype=torch.float32,
    )

    out = torch.empty_like(x)

    pid_grid_3d_kernel[GRID](
        x,
        out,
        BLOCK=BLOCK,
    )

    torch.cuda.synchronize()

    expected = x.clone()

    for linear_pid in range(NUM_PROGRAMS):
        begin = linear_pid * BLOCK
        end = begin + BLOCK

        expected[begin:end] += (
            linear_pid + NUM_PROGRAMS
        )

    torch.testing.assert_close(
        out,
        expected,
    )

    print("grid =", GRID)
    print("BLOCK =", BLOCK)
    print("programs =", NUM_PROGRAMS)
    print("N =", N)
    print("correctness: PASS")


if __name__ == "__main__":
    main()
