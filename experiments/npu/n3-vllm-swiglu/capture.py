import ast
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch
import triton

p = Path(__file__).resolve().parent
root = p.parents[2]

source = (
    root / ".venv-vllm/lib/python3.12/site-packages/vllm"
    / "model_executor/layers/activation.py"
)

name = "_swiglustep_and_mul_kernel"

text = source.read_text()
tree = ast.parse(text)

fn = next(
    n for n in tree.body
    if isinstance(n, ast.FunctionDef)
    and n.name == name
)

names = [a.arg for a in fn.args.args]

assert names == [
    "o_ptr", "o_stride",
    "x_ptr", "x_stride",
    "limit", "d", "BLOCK_SIZE",
], names

# 保留原始 decorator 與 function body
start = min(d.lineno for d in fn.decorator_list)

body = "".join(
    text.splitlines(keepends=True)[start-1:fn.end_lineno]
)

kernel_file = p / "original_kernel.py"

kernel_file.write_text(
    "import triton\n"
    "import triton.language as tl\n\n"
    + body + "\n"
)

extracted = ast.parse(kernel_file.read_text()).body[-1]

assert ast.dump(fn) == ast.dump(extracted)

print("Original kernel AST identical: True")

spec = importlib.util.spec_from_file_location(
    "original_kernel", kernel_file
)

module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)

kernel = getattr(module, name)

triton.runtime.driver.set_active_to_cpu()
torch.set_num_threads(8)

rng = np.random.default_rng(42)

M, D, BLOCK = 16, 2048, 1024
limit = 7.0

x = torch.from_numpy(
    rng.uniform(-12, 12, (M, 2 * D)).astype(np.float16)
)

out = torch.empty((M, D), dtype=torch.float16)

grid = (M, triton.cdiv(D, BLOCK))

values = [
    out, out.stride(0),
    x, x.stride(0),
    limit, D, BLOCK,
]

print("Grid:", grid)

compiled = kernel[grid](
    *values, num_cpu_threads=8
)

ttir = compiled.asm["ttir"]
(p / "captured.ttir").write_text(ttir)

# 計算獨立的 PyTorch reference
gate, up = x.float().chunk(2, dim=-1)

ref = (
    (gate * torch.sigmoid(gate)).clamp(max=limit)
    * up.clamp(-limit, limit)
).half()

err = (out.float() - ref.float()).abs()

correct = torch.allclose(
    out, ref, rtol=2e-3, atol=2e-4
)

print("Max error:", err.max().item())
print("Correct:", correct)

assert correct

np.save(p / "x.npy", x.numpy())
np.save(p / "reference.npy", ref.numpy())
np.save(p / "triton_output.npy", out.numpy())

# 保存真實 launch metadata
args = []
ranges = []

for i, (arg_name, v) in enumerate(zip(names, values)):

    a = {
        "source_arg_index": i,
        "name": arg_name,
        "constexpr": i >= 4,
    }

    if isinstance(v, torch.Tensor):

        a.update({
            "kind": "tensor",
            "shape": list(v.shape),
            "strides": list(v.stride()),
            "dtype": str(v.dtype),
            "device": str(v.device),
            "storage_offset": v.storage_offset(),
            "element_bytes": v.element_size(),
            "nonnull": v.data_ptr() != 0,
            "contiguous": v.is_contiguous(),
        })

        ranges.append((
            v.data_ptr(),
            v.data_ptr() + v.numel() * v.element_size(),
        ))

    else:

        a.update({
            "kind": "scalar",
            "value": v,
        })

    args.append(a)

ranges.sort()

disjoint = all(
    a[1] <= b[0]
    for a, b in zip(ranges, ranges[1:])
)

assert disjoint

manifest = {
    "kernel": name,
    "source_file": str(source),
    "source_file_sha256": hashlib.sha256(
        source.read_bytes()
    ).hexdigest(),
    "kernel_source_sha256": hashlib.sha256(
        kernel_file.read_bytes()
    ).hexdigest(),
    "grid": [*grid, 1],
    "arguments": args,
    "backend_options": {"num_cpu_threads": 8},
    "host_contracts": {
        "contiguous_nonempty_cpu_tensors": True,
        "disjoint_tensor_byte_ranges_at_capture": disjoint,
    },
    "ttir_sha256": hashlib.sha256(ttir.encode()).hexdigest(),
    "triton_version": triton.__version__,
}

(p / "launch.json").write_text(
    json.dumps(manifest, indent=2)
)

print("Capture: PASS")
