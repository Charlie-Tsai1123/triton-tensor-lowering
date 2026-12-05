#!/usr/bin/env python3

import argparse
import csv
import re
import subprocess
from pathlib import Path


PATTERNS = {
    "total": r"Original TT memory ops\s*:\s*(\d+)",
    "structured_coverage": r"Structured-pass coverage\s*:\s*(\d+)",
    "unstructured_fallback": r"Unstructured fallback\s*:\s*(\d+)",
    "regular": r"Regular Structured\s*:\s*(\d+)",
    "gather_scatter": r"Gather/Scatter Structured\s*:\s*(\d+)",
    "other_structured": r"Other/Unclassified Structured\s*:\s*(\d+)",
    "generic_unstructured": r"Generic Unstructured\s*:\s*(\d+)",
    "unsupported": r"Unsupported\s*:\s*(\d+)",
}


def extract(pattern, text):
    m = re.search(pattern, text)
    return int(m.group(1)) if m else None


def pct(value, total):
    if total == 0:
        return 0.0
    return value * 100.0 / total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dump_dir")
    parser.add_argument(
        "--output",
        default="results/model/kernels.csv",
    )
    parser.add_argument(
        "--script",
        default=str(
            Path.home()
            / "workspace/triton-ratio/scripts/count_paths.sh"
        ),
    )
    args = parser.parse_args()

    dump_dir = Path(args.dump_dir).resolve()
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)

    ttirs = sorted(dump_dir.rglob("*.ttir"))

    if not ttirs:
        raise SystemExit(f"No .ttir files found under {dump_dir}")

    rows = []

    totals = {
        "total": 0,
        "structured_coverage": 0,
        "unstructured_fallback": 0,
        "regular": 0,
        "gather_scatter": 0,
        "other_structured": 0,
        "generic_unstructured": 0,
        "unsupported": 0,
    }

    print(f"Found {len(ttirs)} TTIR files")
    print()

    for i, ttir in enumerate(ttirs, 1):
        print(f"[{i}/{len(ttirs)}] {ttir.name}")

        proc = subprocess.run(
            [args.script, str(ttir)],
            text=True,
            capture_output=True,
        )

        if proc.returncode != 0:
            print("  FAIL")
            rows.append({
                "kernel": ttir.stem,
                "path": str(ttir),
                "status": "FAIL",
                "error": proc.stderr.strip(),
            })
            continue

        text = proc.stdout

        values = {
            key: extract(pattern, text)
            for key, pattern in PATTERNS.items()
        }

        if any(v is None for v in values.values()):
            print("  PARSE_FAIL")
            rows.append({
                "kernel": ttir.stem,
                "path": str(ttir),
                "status": "PARSE_FAIL",
                "error": "Could not parse analyzer output",
            })
            continue

        for key in totals:
            totals[key] += values[key]

        row = {
            "kernel": ttir.stem,
            "path": str(ttir),
            "status": "OK",
            **values,
            "regular_pct": pct(values["regular"], values["total"]),
            "gather_scatter_pct": pct(
                values["gather_scatter"],
                values["total"],
            ),
            "generic_unstructured_pct": pct(
                values["generic_unstructured"],
                values["total"],
            ),
            "unsupported_pct": pct(
                values["unsupported"],
                values["total"],
            ),
            "error": "",
        }

        rows.append(row)

        print(
            "  "
            f"total={values['total']} "
            f"regular={values['regular']} "
            f"gs={values['gather_scatter']} "
            f"unstructured={values['generic_unstructured']} "
            f"unsupported={values['unsupported']}"
        )

    fields = [
        "kernel",
        "path",
        "status",
        "total",
        "structured_coverage",
        "unstructured_fallback",
        "regular",
        "gather_scatter",
        "other_structured",
        "generic_unstructured",
        "unsupported",
        "regular_pct",
        "gather_scatter_pct",
        "generic_unstructured_pct",
        "unsupported_pct",
        "error",
    ]

    with output.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=fields,
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(rows)

    total = totals["total"]

    print()
    print("========================================")
    print(" Aggregate Static Memory-Access Results")
    print("========================================")
    print()
    print(f"TTIR files                     : {len(ttirs)}")
    print(f"Successfully analyzed          : {sum(r['status'] == 'OK' for r in rows)}")
    print(f"Total TT memory ops            : {total}")
    print()
    print("Pass routing")
    print("----------------------------------------")
    print(
        f"Structured-pass coverage       : "
        f"{totals['structured_coverage']} "
        f"({pct(totals['structured_coverage'], total):.2f}%)"
    )
    print(
        f"Unstructured fallback          : "
        f"{totals['unstructured_fallback']} "
        f"({pct(totals['unstructured_fallback'], total):.2f}%)"
    )
    print(
        f"Unsupported                    : "
        f"{totals['unsupported']} "
        f"({pct(totals['unsupported'], total):.2f}%)"
    )
    print()
    print("Access pattern")
    print("----------------------------------------")
    print(
        f"Regular Structured             : "
        f"{totals['regular']} "
        f"({pct(totals['regular'], total):.2f}%)"
    )
    print(
        f"Gather/Scatter Structured      : "
        f"{totals['gather_scatter']} "
        f"({pct(totals['gather_scatter'], total):.2f}%)"
    )
    print(
        f"Other Structured               : "
        f"{totals['other_structured']} "
        f"({pct(totals['other_structured'], total):.2f}%)"
    )
    print(
        f"Generic Unstructured           : "
        f"{totals['generic_unstructured']} "
        f"({pct(totals['generic_unstructured'], total):.2f}%)"
    )
    print(
        f"Unsupported                    : "
        f"{totals['unsupported']} "
        f"({pct(totals['unsupported'], total):.2f}%)"
    )
    print()
    print(f"CSV: {output}")


if __name__ == "__main__":
    main()
