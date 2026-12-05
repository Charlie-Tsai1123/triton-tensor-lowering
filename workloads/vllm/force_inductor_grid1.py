import inspect


def enable_force_inductor_grid1():
    # ============================================================
    # Newer PyTorch:
    # torch._inductor.heuristics.triton_codegen.pointwise
    # ============================================================
    try:
        from torch._inductor.heuristics.triton_codegen.pointwise import (
            PointwiseHeuristic,
        )
        from torch._inductor.runtime.hints import TRITON_MAX_BLOCK

        if getattr(PointwiseHeuristic, "_grid1_patched", False):
            return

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
                    f"[grid1] size_hint={x}, "
                    f"force XBLOCK={x}"
                )

                return [
                    triton_config_fn(
                        size_hints,
                        x,
                    )
                ]

            print(
                f"[grid1] size_hint={x} > max={max_x}, "
                "fallback to normal Inductor"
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
        PointwiseHeuristic._grid1_patched = True

        print("[grid1] patched newer PointwiseHeuristic")
        return

    except ModuleNotFoundError:
        pass

    # ============================================================
    # Older PyTorch / current vLLM environment:
    # torch._inductor.runtime.triton_heuristics.pointwise
    # ============================================================
    import torch._inductor.runtime.triton_heuristics as th

    if getattr(th, "_grid1_patched", False):
        return

    original_pointwise = th.pointwise

    def grid1_pointwise(
        size_hints,
        triton_meta,
        tile_hint=None,
        filename=None,
        min_elem_per_thread=0,
        inductor_meta=None,
        **kwargs,
    ):
        dims = len(size_hints)

        print(
            f"[grid1] pointwise dims={dims} "
            f"size_hints={dict(size_hints)}"
        )

        if dims == 1:
            x = int(size_hints["x"])
            max_x = th.TRITON_MAX_BLOCK["X"]

            if x <= max_x:
                print(
                    f"[grid1] size_hint={x}, "
                    f"force XBLOCK={x}"
                )

                config = th.triton_config(
                    size_hints,
                    x,
                    min_elem_per_thread=min_elem_per_thread,
                )

                # Some intermediate PyTorch versions support this mode.
                if kwargs.get("return_configs", False):
                    return [config]

                return th.cached_autotune(
                    size_hints,
                    [config],
                    triton_meta=triton_meta,
                    inductor_meta=inductor_meta,
                    heuristic_type=th.HeuristicType.POINTWISE,
                    filename=filename,
                )

            print(
                f"[grid1] size_hint={x} > max={max_x}, "
                "fallback to normal Inductor"
            )

        # Preserve compatibility with different pointwise() signatures.
        original_sig = inspect.signature(original_pointwise)

        call_kwargs = {
            "tile_hint": tile_hint,
            "filename": filename,
            "min_elem_per_thread": min_elem_per_thread,
            "inductor_meta": inductor_meta,
        }

        for key, value in kwargs.items():
            if key in original_sig.parameters:
                call_kwargs[key] = value

        return original_pointwise(
            size_hints,
            triton_meta,
            **call_kwargs,
        )

    th.pointwise = grid1_pointwise
    th._grid1_patched = True

    print("[grid1] patched legacy triton_heuristics.pointwise")