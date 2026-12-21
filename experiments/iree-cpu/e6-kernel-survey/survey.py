from pathlib import Path
import re
import csv

root = (
    Path.home()
    / "workspace/triton-tensor-lowering"
    / "results/qwen_coverage_audit_softmax_stage1"
)

patterns = {
    "pid": r"\btt\.get_program_id\b",
    "num_programs": r"\btt\.get_num_programs\b",
    "reduce": r"\btt\.reduce\b",
    "dot": r"\btt\.dot\b",
    "for": r"\bscf\.for\b",
    "while": r"\bscf\.while\b",
    "atomic": r"\btt\.atomic_\w+\b",
    "gather": r"\btt\.gather\b",
    "tptr": r"\btts\.make_tptr\b",
    "load": r"\btts\.load\b",
    "store": r"\btts\.store\b",
}

rows = []

for case in sorted(root.glob("case_*")):
    if not case.is_dir():
        continue

    for path in sorted(case.iterdir()):
        if path.suffix not in (".ttir", ".mlir"):
            continue

        text = path.read_text(errors="replace")

        # Survey available early Triton IR
        # and the existing TTS midopt stage.
        if path.name != "02_midopt.mlir":
            if "tt.func" not in text:
                continue

        name = re.search(
            r'(?:tt|func)\.func\s+'
            r'(?:(?:public|private)\s+)?'
            r'@([^\s(]+)',
            text,
        )

        row = {
            "case": case.name,
            "file": path.name,
            "kernel": name.group(1) if name else "?",
        }

        for key, pattern in patterns.items():
            row[key] = len(re.findall(pattern, text))

        rows.append(row)

if not rows:
    print("No matching IR files found.")
    raise SystemExit(1)

with open("survey.csv", "w") as f:
    writer = csv.DictWriter(
        f, fieldnames=list(rows[0])
    )
    writer.writeheader()
    writer.writerows(rows)

print("Unique cases:",
      len({r["case"] for r in rows}))

print("IR files analyzed:", len(rows))
print()

for row in rows:
    features = " ".join(
        f"{k}={row[k]}"
        for k in patterns
        if row[k]
    )

    print(
        f'{row["case"]:10s} '
        f'{row["file"]:28s} '
        f'{features}'
    )
    print(f'  Kernel: {row["kernel"]}')
