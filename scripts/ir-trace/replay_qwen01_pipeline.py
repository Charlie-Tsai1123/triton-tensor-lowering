from pathlib import Path
import os
import subprocess
import sys

# Resolve the project from this script's actual location.
PROJECT = Path(__file__).resolve().parents[2]

SOURCE = PROJECT / "examples/qwen-kernel01/00_annotated.ttir"

OUT = Path(
    os.environ.get(
        "IR_OUT",
        str(PROJECT / "results/qwen01-replay"),
    )
).expanduser().resolve()

OUT.mkdir(parents=True, exist_ok=True)


def find_tool(env_name, candidates):
    override = os.environ.get(env_name)

    if override:
        candidates = [Path(override).expanduser()]

    for path in candidates:
        if path.is_file():
            return path.resolve()

    raise RuntimeError(
        f"Cannot find {env_name}. "
        f"Set {env_name} to the compiled optimizer path."
    )


# Triton-Shared optimizer
ts_candidates = sorted(
    (PROJECT / "triton/build").glob(
        "*/third_party/triton_shared/tools/"
        "triton-shared-opt/triton-shared-opt"
    )
)

TSOPT = find_tool(
    "TRITON_SHARED_OPT",
    ts_candidates,
)

# StableHLO optimizer
SHOPT = find_tool(
    "STABLEHLO_OPT",
    [
        PROJECT / "stablehlo-build/bin/stablehlo-opt",
        PROJECT.parent / "stablehlo-build/bin/stablehlo-opt",
    ],
)

if not SOURCE.is_file():
    raise RuntimeError(f"Missing input IR: {SOURCE}")


def run_stage(name, optimizer, source, flags):
    dest = OUT / name

    cmd = [
        str(optimizer),
        str(source),
        *flags,
        "-o",
        str(dest),
    ]

    print(f"Running: {name}", flush=True)

    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
    )

    (OUT / f"{name}.log").write_text(
        "$ " + " ".join(cmd) + "\n"
        + result.stdout + "\n"
        + result.stderr
    )

    if result.returncode != 0:
        print(result.stderr[-3000:], file=sys.stderr)
        raise SystemExit(result.returncode)

    print(f"PASS: {name}")
    return dest


stages = [
    ("01_structured.mlir", [
        "--triton-to-structured",
    ]),
    ("02_midopt.mlir", [
        "--canonicalize", "--cse",
    ]),
    ("03_unstructured.mlir", [
        "--triton-to-unstructured",
    ]),
    ("04_linalg.mlir", [
        "--triton-arith-to-linalg="
        "pids-to-func-args=false "
        "tt-to-func-func=false",
    ]),
    ("05_structured_tensor.mlir", [
        "--structured-to-tensor",
    ]),
    ("06_unstructured_tensor.mlir", [
        "--unstructured-to-tensor",
    ]),
    ("07_final_abi.mlir", [
        "--arg-to-tensor",
        "--canonicalize",
        "--cse",
    ]),
    ("08_whole_grid_tensor.mlir", [
        "--whole-grid-to-tensor",
        "--canonicalize",
        "--cse",
    ]),
]

current = SOURCE

for name, flags in stages:
    current = run_stage(
        name, TSOPT, current, flags
    )

current = run_stage(
    "09_stablehlo.mlir",
    SHOPT,
    current,
    [
        "--v8-tensor-to-stablehlo",
        "--verify-each",
    ],
)

print()
print("=== PIPELINE PASS ===")
print("Input:", SOURCE)
print("Output:", OUT)
