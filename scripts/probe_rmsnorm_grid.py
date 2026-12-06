from pathlib import Path
import json
import re
import sys

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "scripts/metadata"))

from annotate_inductor_ttir_with_grid import (
    read_wrapper,
    get_sig_span,
    inject_grid,
)

SRC = ROOT / "dumps/inductor/qwen05b_annotated_grid"
OUT = ROOT / "results/rmsnorm_grid_probe"

report = json.loads(
    (SRC / "annotation_report.json").read_text()
)

wrapper = ROOT / report["wrapper"]

assert wrapper.is_file(), f"Missing wrapper: {wrapper}"

print("Wrapper:", wrapper)

scan = read_wrapper(wrapper)
sources = sorted(SRC.rglob("*.ttir"))

assert len(sources) == 20

cases = {
    4: 10,
    6: 11,
    11: 9,
    13: 13,
    14: 12,
}

for case, suffix in cases.items():
    src = sources[case - 1]
    text = src.read_text()

    kernel, start, end = get_sig_span(text)
    sig = text[start:end]

    assert kernel.endswith(f"_rsqrt_{suffix}")
    assert "embedding" not in kernel
    assert "tts.grid" not in text

    calls = scan.launch_scalar_args[kernel]

    def scalar_value(name):
        m = re.search(
            rf"%{name}\s*:\s*i(?:32|64)\b",
            sig,
        )
        assert m, f"Missing scalar: {name}"

        index = len(
            re.findall(r"%[\w.$]+\s*:", sig[:m.start()])
        )

        values = {call[index] for call in calls}

        assert len(values) == 1, values
        value = next(iter(values))

        assert type(value) is int and value > 0

        return value

    xnumel = scalar_value("xnumel")
    rnumel = scalar_value("r0_numel")

    assert re.findall(
        r"tt\.get_program_id\s+([xyz])", text
    ) == ["x"]

    assert re.search(
        r"%xoffset\s*=\s*tt\.get_program_id\s+x", text
    )

    assert re.search(
        rf"%xmask\s*=\s*arith\.constant\s+{xnumel}\s*:",
        text,
    )

    assert re.search(
        r"arith\.cmpi\s+slt,\s*%xoffset,\s*%xmask",
        text,
    )

    assert re.search(
        rf"%r0_mask\s*=\s*arith\.constant\s+dense<{rnumel}>",
        text,
    )

    m = re.search(
        r"%r0_index\s*=\s*tt\.make_range\s*"
        r"\{end\s*=\s*(\d+)\s*:\s*i32,"
        r"\s*start\s*=\s*0\s*:\s*i32\}",
        text,
    )

    assert m, "Missing reduction range"

    rblock = int(m.group(1))

    assert rnumel <= rblock
    assert re.search(
        r'"tt\.reduce".*axis\s*=\s*1\s*:', text
    )

    grid = xnumel

    annotated, error = inject_grid(text, grid)
    assert error is None, error

    case_dir = OUT / f"case_{case:02d}"
    case_dir.mkdir(parents=True, exist_ok=True)

    dest = case_dir / "00_annotated.ttir"
    dest.write_text(annotated)

    print()
    print(f"=== Case {case:02d} ===")
    print("Kernel:", kernel)
    print("Wrapper launches:", len(calls))
    print("XNUMEL:", xnumel)
    print("RNUMEL:", rnumel)
    print("RBLOCK:", rblock)
    print("Inferred grid:", [grid, 1, 1])
    print("Output:", dest)

print("\nRMSNorm grid probe PASS")
