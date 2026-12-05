import importlib.util
from pathlib import Path
import sys

import torch

src = (
    Path.home()
    / "workspace/triton-ratio/.cache"
    / "inductor_qwen_metadata_20261109_120729/ad"
    / "cadmz7mbhiamcggedbg5rut3ers2mfl36kbm5dxqyxml5u7h6mnd.py"
)

assert src.exists(), f"Wrapper not found: {src}"

spec = importlib.util.spec_from_file_location(
    "qwen_kernel01_source", src
)
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)

N = 114688

x = torch.randn(
    N, device="cuda", dtype=torch.float16
)
y = torch.empty_like(x)

print("Running original Triton Kernel 01...")

module.triton_poi_fused_clone_transpose_view_4.run(
    x,
    y,
    N,
    stream=module.get_raw_stream(0),
)

torch.cuda.synchronize()

assert torch.isfinite(y).all()

print("PASS: Triton Kernel 01 executed")
print("Input:", tuple(x.shape), x.dtype)
print("Output:", tuple(y.shape), y.dtype)
