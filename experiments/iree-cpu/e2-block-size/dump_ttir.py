import sys
from pathlib import Path

sys.path.insert(0, "../e1-gemm")

from bench_triton import matmul_kernel

import triton
from triton.compiler.compiler import ASTSource, make_backend
from triton._C.libtriton import ir

target = triton.runtime.driver.active.get_current_target()
backend = make_backend(target)
options = backend.parse_options({})

cases = [
    (256, 32, 128, 32),
    (256, 256, 256, 32),
    (256, 256, 256, 256),
    (1024, 1024, 1024, 1024),
    (2048, 2048, 2048, 2048),
]

for size, bm, bn, bk in cases:
    name = f"gemm_{size}_{bm}_{bn}_{bk}"

    print(f"\n=== {name} ===", flush=True)

    constants = {
        "M": size,
        "N": size,
        "K": size,
        "BM": bm,
        "BN": bn,
        "BK": bk,
    }

    signature = {
        "A": "*fp32",
        "B": "*fp32",
        "C": "*fp32",
        **{k: "constexpr" for k in constants},
    }

    try:
        src = ASTSource(
            fn=matmul_kernel,
            signature=signature,
            constexprs=constants,
        )

        context = ir.context()
        ir.load_dialects(context)
        backend.load_dialects(context)

        mod = src.make_ir(
            target,
            options,
            backend.get_codegen_implementation(options),
            backend.get_module_map(),
            context,
        )

        mod = backend.make_ttir(mod, {}, options)

        Path(f"{name}.ttir").write_text(str(mod))

        print("Grid:", (size // bm, size // bn))
        print("Reduction iterations:", size // bk)
        print("TTIR generation: SUCCESS")

    except Exception as e:
        print("TTIR generation: FAILED")
        print(type(e).__name__, str(e))
