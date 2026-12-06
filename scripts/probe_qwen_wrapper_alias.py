from pathlib import Path
from types import SimpleNamespace
import ast
import importlib.util
import hashlib
import json
import sys
import torch

from qwen_multi_output_litert import (
    ROOT,
    KERNEL,
    check_disjoint,
    wrapper_path,
)

path = wrapper_path(SimpleNamespace(wrapper=None))
source = path.read_text()

tree = ast.parse(source)

sites = sorted(
    n.lineno for n in ast.walk(tree)
    if isinstance(n, ast.Call)
    and isinstance(n.func, ast.Attribute)
    and n.func.attr == "run"
    and isinstance(n.func.value, ast.Name)
    and n.func.value.id == KERNEL
)

assert len(sites) == 11, sites

spec = importlib.util.spec_from_file_location(
    "qwen_alias_probe_wrapper", path
)

mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)

original = getattr(mod, KERNEL)

records = []

out = ROOT / "results/qwen_wrapper_alias"
out.mkdir(parents=True, exist_ok=True)

report = out / "case14_alias_report.json"
report.unlink(missing_ok=True)


class GuardedKernel:
    def __getattr__(self, name):
        return getattr(original, name)

    def run(self, *args, **kwargs):
        line = sys._getframe(1).f_lineno

        assert len(args) >= 9
        assert tuple(args[7:9]) == (128, 896)

        buffers = args[:7]

        try:
            check_disjoint(buffers)
        except ValueError as exc:
            print(f"Line {line}: REJECT: {exc}")
            records.append({
                "line": line,
                "status": "REJECT",
                "reason": str(exc),
            })
            raise

        records.append({
            "line": line,
            "status": "PASS",
            "pointer_args": 7,
            "pairwise_checks": 21,
        })

        print(
            f"Launch {len(records):02d}: "
            f"line {line}: disjoint PASS",
            flush=True,
        )

        return original.run(*args, **kwargs)


setattr(mod, KERNEL, GuardedKernel())

success = False

try:
    torch.manual_seed(2026)

    with torch.inference_mode():
        args = mod.get_args()

        print("Wrapper inputs:", len(args))

        # Use scaled synthetic benchmark inputs.
        for arg in args:
            if isinstance(arg, torch.Tensor):
                if arg.is_floating_point():
                    arg.mul_(0.02)

        print("Running original Qwen wrapper")

        outputs = mod.call(list(args))

        torch.cuda.synchronize()

    observed = sorted(r["line"] for r in records)

    assert observed == sites, (observed, sites)
    assert all(r["status"] == "PASS" for r in records)

    success = True

finally:
    setattr(mod, KERNEL, original)

    report.write_text(json.dumps({
        "status": "PASS" if success else "FAIL",
        "wrapper": str(path),
        "wrapper_sha256": hashlib.sha256(
            path.read_bytes()
        ).hexdigest(),
        "input_kind": "scaled synthetic benchmark",
        "expected_sites": sites,
        "observed_launches": records,
    }, indent=2) + "\n")

    print("Report:", report)

if success:
    print("Case 14 wrapper alias probe PASS: 11/11")
