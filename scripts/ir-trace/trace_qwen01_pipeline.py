from pathlib import Path
import os
import shutil
import subprocess

ROOT = Path.home() / "workspace"
PROJECT = ROOT / "triton-ratio"

OUT = Path(os.environ["IR_OUT"])
OUT.mkdir(parents=True, exist_ok=True)

TSOPT = PROJECT / (
    "triton/build/cmake.linux-x86_64-cpython-3.14/"
    "third_party/triton_shared/tools/"
    "triton-shared-opt/triton-shared-opt"
)

SHOPT = ROOT / "stablehlo-build/bin/stablehlo-opt"

for binary in (TSOPT, SHOPT):
    if not binary.is_file():
        raise RuntimeError(f"Optimizer not found: {binary}")

# Find the annotated TTIR of the same Qwen kernel.
TTIR_ROOT = (
    PROJECT / "dumps/inductor/qwen05b_annotated_grid"
)

kernel_name = "triton_poi_fused_clone_transpose_view_4.ttir"
matches = sorted(TTIR_ROOT.rglob(kernel_name))

if not matches:
    raise RuntimeError(
        f"Annotated TTIR not found under {TTIR_ROOT}"
    )

source = matches[0]

# Save a copy of the original GPU compiler dump.
raw_matches = sorted(
    (OUT / "triton_dump").rglob(
        "triton_poi_fused_clone_transpose_view_4.ttir"
    )
)
if raw_matches:
    shutil.copyfile(raw_matches[0], OUT / "00_raw.ttir")
    print("[RAW TTIR]", raw_matches[0])
else:
    print("[WARNING] Raw TTIR dump not found")

annotated = OUT / "00_annotated.ttir"
shutil.copyfile(source, annotated)

print("[ANNOTATED TTIR]", source)
print()

def run_stage(name, binary, source, flags):
    dest = OUT / name

    cmd = [
        str(binary),
        str(source),
        *flags,
        "-o",
        str(dest),
    ]

    print("Running:", name, flush=True)

    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
    )

    log = OUT / (name + ".log")
    log.write_text(
        "$ " + " ".join(cmd) + "\n"
        + result.stdout + "\n"
        + result.stderr
    )

    if result.returncode != 0:
        print("FAIL:", name)
        print(result.stderr[-4000:])
        print("Log:", log)
        raise SystemExit(result.returncode)

    if not dest.is_file():
        raise RuntimeError(f"Missing output: {dest}")

    print(f"PASS: {name} ({dest.stat().st_size} bytes)")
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

current = annotated

for name, flags in stages:
    current = run_stage(name, TSOPT, current, flags)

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
print("=== COMPLETE PIPELINE PASS ===")
print("All intermediate IR files saved in:")
print(OUT)
