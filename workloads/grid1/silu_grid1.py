import argparse
import torch

from torch._inductor.heuristics.triton_codegen.pointwise import PointwiseHeuristic
from torch._inductor.runtime.hints import TRITON_MAX_BLOCK


def force_whole_tensor_1d():
    original = PointwiseHeuristic._configs_1d

    def grid1_configs(
        self,
        size_hints,
        bs,
        hinted_configs,
        triton_config_fn,
        inductor_meta,
    ):
        x = int(size_hints["x"])
        max_x = TRITON_MAX_BLOCK["X"]

        if x <= max_x:
            print(
                f"[grid1 experiment] "
                f"size_hint={x}, force XBLOCK={x}"
            )

            return [
                triton_config_fn(
                    size_hints,
                    x,
                )
            ]

        print(
            f"[grid1 experiment] "
            f"size_hint={x} > max XBLOCK={max_x}, fallback"
        )

        return original(
            self,
            size_hints,
            bs,
            hinted_configs,
            triton_config_fn,
            inductor_meta,
        )

    PointwiseHeuristic._configs_1d = grid1_configs


def fn(x):
    return torch.nn.functional.silu(x)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--force-grid1", action="store_true")
    args = parser.parse_args()

    if args.force_grid1:
        force_whole_tensor_1d()

    # 3000 -> size hint 通常會 round 到 4096，
    # 因此適合測試 XBLOCK=4096, grid=1。
    x = torch.randn(
        3000,
        device="cuda",
        dtype=torch.float16,
    )

    ref = fn(x)

    compiled = torch.compile(
        fn,
        backend="inductor",
        fullgraph=True,
    )

    out = compiled(x)
    torch.cuda.synchronize()

    torch.testing.assert_close(out, ref)

    print("input shape:", x.shape)
    print("correctness: PASS")


if __name__ == "__main__":
    main()