from pathlib import Path
import csv
import os
import subprocess

ROOT = Path(__file__).resolve().parents[1]
TTIR_ROOT = Path(os.environ.get("QWEN_TTIR_ROOT", str(ROOT / "dumps/inductor/qwen05b_annotated_grid"))).resolve()
OUT = Path(os.environ.get("QWEN_AUDIT_OUT", str(ROOT / "results/qwen_coverage_audit"))).resolve()
OUT.mkdir(parents=True, exist_ok=True)

ts_candidates = sorted(
    (ROOT / "triton/build").glob(
        "*/third_party/triton_shared/tools/"
        "triton-shared-opt/triton-shared-opt"
    )
)

TSOPT = Path(
    os.environ.get(
        "TRITON_SHARED_OPT",
        str(ts_candidates[0]) if ts_candidates else "",
    )
)

SHOPT = Path(
    os.environ.get(
        "STABLEHLO_OPT",
        str(ROOT.parent / "stablehlo-build/bin/stablehlo-opt"),
    )
)

assert TSOPT.is_file(), f"Missing Triton-Shared optimizer: {TSOPT}"
assert SHOPT.is_file(), f"Missing StableHLO optimizer: {SHOPT}"

sources = sorted(TTIR_ROOT.rglob("*.ttir"))
assert sources, f"No annotated TTIR found under {TTIR_ROOT}"

stages = [
    ("01_structured", TSOPT, ["--triton-to-structured"]),
    ("02_midopt", TSOPT, ["--canonicalize", "--cse"]),
    ("03_unstructured", TSOPT, ["--triton-to-unstructured"]),
    ("04_linalg", TSOPT, [
        "--triton-arith-to-linalg="
        "pids-to-func-args=false tt-to-func-func=false"
    ]),
    ("05_structured_tensor", TSOPT, ["--structured-to-tensor"]),
    ("06_unstructured_tensor", TSOPT, ["--unstructured-to-tensor"]),
    ("07_final_abi", TSOPT, [
        "--arg-to-tensor", "--canonicalize", "--cse"
    ]),
    ("08_whole_grid_tensor", TSOPT, [
        "--whole-grid-to-tensor", "--canonicalize", "--cse"
    ]),
    ("09_stablehlo", SHOPT, [
        "--v8-tensor-to-stablehlo", "--verify-each"
    ]),
]

rows = []

for index, source in enumerate(sources, 1):
    case_dir = OUT / f"case_{index:02d}"
    case_dir.mkdir(exist_ok=True)

    current = source
    completed = 0
    failure = ""
    detail = ""

    for name, tool, flags in stages:
        dest = case_dir / f"{name}.mlir"
        dest.unlink(missing_ok=True)
        cmd = [str(tool), str(current), *flags, "-o", str(dest)]

        try:
            result = subprocess.run(
                cmd, capture_output=True, text=True, timeout=120
            )
            log = result.stdout + "\n" + result.stderr
            (case_dir / f"{name}.log").write_text(log)

            if result.returncode != 0 or not dest.is_file():
                failure = name
                errors = [
                    line.strip()
                    for line in log.splitlines()
                    if "error:" in line.lower()
                ]
                detail = (errors[0] if errors else log.strip()[-250:])[:250]
                break

        except subprocess.TimeoutExpired:
            failure = name
            detail = "Timeout"
            break

        current = dest
        completed += 1

    status = "IR_PASS" if completed == len(stages) else "IR_FAIL"

    rows.append({
        "case": index,
        "kernel": source.name,
        "completed_stages": completed,
        "status": status,
        "first_failure": failure,
        "detail": detail,
    })

    print(
        f"[{index:02d}/{len(sources):02d}] "
        f"{status:7} "
        f"{completed}/9 "
        f"{source.name[:55]} "
        f"{failure}",
        flush=True,
    )

csv_path = OUT / "coverage.csv"

with csv_path.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)

passed = sum(row["status"] == "IR_PASS" for row in rows)

print()
print(f"IR_PASS: {passed}/{len(rows)} TTIR files")
print(f"Unique kernel names: {len(set(p.name for p in sources))}")
print(f"Report: {csv_path}")
