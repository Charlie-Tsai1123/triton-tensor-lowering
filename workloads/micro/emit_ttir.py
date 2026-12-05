from pathlib import Path

from triton.backends.compiler import GPUTarget
from triton.compiler.compiler import ASTSource, make_backend
from triton._C.libtriton import ir


def emit_ttir(kernel, signature, constexprs, output_path):
    # Only produce TTIR not lowering to  TTGIR / LLVM / PTX
    # Therefore, we need CUDA compiler target.
    target = GPUTarget("cuda", 90, 32)

    backend = make_backend(target)

    context = ir.context()
    ir.load_dialects(context)
    backend.load_dialects(context)

    options = backend.parse_options({})

    src = ASTSource(
        fn=kernel,
        signature=signature,
        constexprs=constexprs,
    )

    module = src.make_ir(
        target,
        options,
        backend.get_codegen_implementation(options),
        backend.get_module_map(),
        context,
    )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(str(module))

    print(f"TTIR written to: {output_path}")