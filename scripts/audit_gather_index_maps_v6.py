
#!/usr/bin/env python3
"""Evaluate a conservative subset of Qwen V5 Gather index IR.

Supported: scalar arith, rank-1 linalg.fill/generic, expand_shape,
and one scf.forall + tensor.gather + parallel_insert_slice.

This is structural index analysis, not a general MLIR interpreter.
Unsupported patterns are reported rather than guessed.
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np

SSA = r'%[A-Za-z_.$0-9-]+'
SSA_RE = re.compile(SSA)


class UnsupportedIR(Exception):
    pass


def signed_div(a, b):
    a = np.asarray(a, dtype=np.int64)
    b = np.asarray(b, dtype=np.int64)

    if np.any(b == 0):
        raise UnsupportedIR("Division by zero")

    quotient = np.abs(a) // np.abs(b)
    sign = np.where((a < 0) != (b < 0), -1, 1)
    return quotient * sign


def calculate(op, a, b):
    if op == "addi":
        return a + b
    if op == "subi":
        return a - b
    if op == "muli":
        return a * b
    if op == "divsi":
        return signed_div(a, b)
    if op == "remsi":
        return a - signed_div(a, b) * b

    raise UnsupportedIR(f"Unsupported arithmetic: {op}")


class IndexEvaluator:

    def __init__(self, text):
        self.constants = {}
        self.scalar_ops = {}
        self.fill_ops = {}
        self.generic_ops = {}
        self.alias_ops = {}

        self.parse(text)

    def parse(self, text):

        # Parse linalg.generic regions separately because local SSA
        # names can be reused by different regions.
        pattern = re.compile(
            rf'(?ms)^\s*({SSA})\s*=\s*linalg\.generic\b'
            rf'(.*?)\n\s*\}}\s*->\s*tensor<([^>]+)>'
        )

        masked = text

        for m in reversed(list(pattern.finditer(text))):

            name, body, result_type = m.groups()

            shape = re.match(
                r'(\d+)xi(?:1|8|16|32|64)\b',
                result_type
            )

            if not shape:
                continue

            size = int(shape.group(1))

            header = body.split("^bb0(", 1)[0]

            ins_match = re.search(
                r'\bins\(\s*(.*?)\s*:\s*tensor<',
                header,
                re.S
            )

            inputs = (
                SSA_RE.findall(ins_match.group(1))
                if ins_match else []
            )

            if "linalg.index 0 : index" in body:
                operation = "iota"

            else:
                ops = re.findall(
                    rf'(?m)^\s*({SSA})\s*=\s*'
                    rf' arith\.(addi|subi|muli|divsi|remsi)'
                    rf'\s+({SSA})\s*,\s*({SSA})\s*:',
                    body
                )

                # Retry without optional whitespace after '='.
                if not ops:
                    ops = re.findall(
                        rf'(?m)^\s*({SSA})\s*=\s*'
                        rf'arith\.(addi|subi|muli|divsi|remsi)'
                        rf'\s+({SSA})\s*,\s*({SSA})\s*:',
                        body
                    )

                if len(ops) != 1:
                    raise UnsupportedIR(
                        f"{name}: unsupported linalg.generic body"
                    )

                yielded = re.search(
                    rf'\blinalg\.yield\s+({SSA})\s*:',
                    body
                )

                if not yielded or yielded.group(1) != ops[0][0]:
                    raise UnsupportedIR(
                        f"{name}: unsupported yield"
                    )

                block = re.search(
                    r'\^bb0\(([^)]*)\):',
                    body
                )

                if not block:
                    raise UnsupportedIR(
                        f"{name}: missing block arguments"
                    )

                args = SSA_RE.findall(block.group(1))

                if len(args) < len(inputs):
                    raise UnsupportedIR(
                        f"{name}: inconsistent inputs"
                    )

                operation = (
                    ops[0][1],
                    ops[0][2],
                    ops[0][3],
                    args[:len(inputs)]
                )

            self.generic_ops[name] = (
                size, inputs, operation
            )

            # Exclude the nested region from scalar SSA parsing.
            masked = (
                masked[:m.start()]
                + "\n" * m.group(0).count("\n")
                + masked[m.end():]
            )

        for m in re.finditer(
            rf'(?m)^\s*({SSA})\s*=\s*arith\.constant'
            rf'\s+(-?\d+)\s*:\s*(?:index|i\d+)\b',
            masked
        ):
            self.constants[m.group(1)] = int(m.group(2))

        for m in re.finditer(
            rf'(?m)^\s*({SSA})\s*=\s*arith\.'
            rf'(index_cast|index_castui|extsi|extui|'
            rf'trunci|addi|subi|muli|divsi|remsi)'
            rf'\s+({SSA})(?:\s*,\s*({SSA}))?',
            masked
        ):
            self.scalar_ops[m.group(1)] = (
                m.group(2),
                m.group(3),
                m.group(4)
            )

        for m in re.finditer(
            rf'(?m)^\s*({SSA})\s*=\s*linalg\.fill'
            rf'\s+ins\(\s*({SSA})\s*:\s*[^)]*\)'
            rf'\s*outs\([^\n]*\)\s*->\s*'
            rf'tensor<(\d+)xi(?:1|8|16|32|64)>',
            masked
        ):
            self.fill_ops[m.group(1)] = (
                m.group(2),
                int(m.group(3))
            )

        for m in re.finditer(
            rf'(?m)^\s*({SSA})\s*=\s*'
            rf'tensor\.(?:expand_shape|cast)\s+({SSA})\b',
            masked
        ):
            self.alias_ops[m.group(1)] = m.group(2)

    def evaluate(self, target, pid_name, pid):

        cache = {pid_name: np.int64(pid)}
        visiting = set()

        def get(name):

            if name in cache:
                return cache[name]

            if name in visiting:
                raise UnsupportedIR(f"Cyclic SSA: {name}")

            visiting.add(name)

            try:

                if name in self.constants:
                    result = np.int64(self.constants[name])

                elif name in self.alias_ops:
                    result = get(self.alias_ops[name])

                elif name in self.scalar_ops:

                    op, lhs, rhs = self.scalar_ops[name]
                    result = get(lhs)

                    if op in (
                        "addi", "subi", "muli",
                        "divsi", "remsi"
                    ):
                        result = calculate(
                            op, result, get(rhs)
                        )

                elif name in self.fill_ops:

                    scalar, size = self.fill_ops[name]
                    value = get(scalar)

                    if np.ndim(value) != 0:
                        raise UnsupportedIR(
                            f"{name}: expected scalar fill"
                        )

                    result = np.full(
                        size, int(value), dtype=np.int64
                    )

                elif name in self.generic_ops:

                    size, inputs, operation = (
                        self.generic_ops[name]
                    )

                    if operation == "iota":
                        result = np.arange(
                            size, dtype=np.int64
                        )

                    else:
                        op, lhs, rhs, args = operation

                        values = {
                            arg: get(src)
                            for arg, src in zip(args, inputs)
                        }

                        if lhs not in values or rhs not in values:
                            raise UnsupportedIR(
                                f"{name}: unsupported block argument"
                            )

                        result = calculate(
                            op,
                            values[lhs],
                            values[rhs]
                        )

                        if np.shape(result) != (size,):
                            raise UnsupportedIR(
                                f"{name}: wrong result shape"
                            )

                else:
                    raise UnsupportedIR(
                        f"Unknown SSA value: {name}"
                    )

                cache[name] = result
                return result

            finally:
                visiting.remove(name)

        return get(target)


def inspect_ir(path):

    text = path.read_text()

    grid = re.search(
        rf'\bscf\.forall\s*\(\s*({SSA})\s*\)'
        rf'\s*in\s*\(\s*(\d+)\s*\)',
        text
    )

    gather = re.search(
        rf'\btensor\.gather\s+({SSA})\[({SSA})\]'
        rf'\s+gather_dims\(\[0\]\)\s*:\s*'
        rf'\(tensor<(\d+)x[^>]+>,\s*'
        rf'tensor<(\d+)x1x[^>]+>\)'
        rf'\s*->\s*tensor<(\d+)x[^>]+>',
        text
    )

    insert = re.search(
        rf'\btensor\.parallel_insert_slice\s+({SSA})'
        rf'\s+into\s+({SSA})'
        rf'\s*\[({SSA})\]\s*\[(\d+)\]\s*\[1\]',
        text
    )

    function = re.search(
        r'\bfunc\.func\b[^\n]*?\)\s*->\s*'
        r'tensor<(\d+)x[^>]+>',
        text
    )

    if not all((grid, gather, insert, function)):
        raise UnsupportedIR(
            "Expected 1D forall + gather + insert"
        )

    for pattern in (
        r'\bscf\.forall\s*\(',
        r'\btensor\.gather\b',
        r'\btensor\.parallel_insert_slice\b'
    ):
        if len(re.findall(pattern, text)) != 1:
            raise UnsupportedIR(
                "Expected exactly one operation of each type"
            )

    pid_name = grid.group(1)
    grid_size = int(grid.group(2))

    index_ssa = gather.group(2)

    parent_size = int(gather.group(3))
    tile_size = int(gather.group(4))
    gather_size = int(gather.group(5))

    output_size = int(function.group(1))
    block_size = int(insert.group(4))

    if (
        tile_size != block_size
        or gather_size != block_size
        or grid_size * block_size != output_size
    ):
        raise UnsupportedIR(
            "Grid, gather, and output sizes differ"
        )

    evaluator = IndexEvaluator(text)

    output_indices = np.empty(
        output_size, dtype=np.int64
    )

    offset_ssa = insert.group(3)

    for pid in range(grid_size):

        output_offset = evaluator.evaluate(
            offset_ssa, pid_name, pid
        )

        indices = evaluator.evaluate(
            index_ssa, pid_name, pid
        )

        if (
            np.ndim(output_offset) != 0
            or int(output_offset) != pid * block_size
        ):
            raise UnsupportedIR(
                f"Program {pid}: unexpected output offset"
            )

        if np.shape(indices) != (block_size,):
            raise UnsupportedIR(
                f"Program {pid}: invalid index shape"
            )

        start = pid * block_size
        end = start + block_size

        output_indices[start:end] = indices

    if (
        np.any(output_indices < 0)
        or np.any(output_indices >= parent_size)
    ):
        raise UnsupportedIR(
            "Gather indices exceed parent tensor"
        )

    counts = np.bincount(
        output_indices,
        minlength=parent_size
    )

    minimum = int(counts.min())
    maximum = int(counts.max())

    if (
        parent_size == output_size
        and minimum == maximum == 1
    ):
        category = "PERMUTATION"

    elif minimum == maximum and minimum > 1:
        category = f"UNIFORM_REUSE_X{minimum}"

    else:
        category = "GENERAL_GATHER"

    result = {
        "file": str(path),
        "parent": parent_size,
        "output": output_size,
        "grid": grid_size,
        "block": block_size,
        "min_reuse": minimum,
        "max_reuse": maximum,
        "classification": category
    }

    return result, output_indices


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--audit", type=Path, required=True
    )
    parser.add_argument(
        "--out", type=Path, required=True
    )

    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    rows = []
    index_maps = {}

    for case in (1, 4, 7, 18):

        files = list(
            args.audit.glob(
                f"{case:02d}_*/07_final_abi.mlir"
            )
        )

        if len(files) != 1:
            raise SystemExit(
                f"Case {case:02d}: expected one IR"
            )

        try:
            result, indices = inspect_ir(files[0])
            result["case"] = f"{case:02d}"

            index_maps[case] = indices

            np.save(
                args.out / f"case_{case:02d}_indices.npy",
                indices
            )

        except (UnsupportedIR, ValueError, TypeError) as error:
            result = {
                "case": f"{case:02d}",
                "file": str(files[0]),
                "classification": f"UNSUPPORTED: {error}"
            }

        rows.append(result)

        print(
            f"{result['case']}: "
            f"{result['classification']}, "
            f"parent={result.get('parent', '?')}, "
            f"output={result.get('output', '?')}, "
            f"reuse={result.get('min_reuse', '?')}"
            f"..{result.get('max_reuse', '?')}"
        )

    comparisons = {}

    for a, b in ((1, 18), (4, 7)):

        if a not in index_maps or b not in index_maps:
            continue

        same = bool(
            np.array_equal(
                index_maps[a],
                index_maps[b]
            )
        )

        comparisons[f"{a:02d}_vs_{b:02d}"] = same

        print(
            f"Case {a:02d} vs {b:02d}: "
            f"identical indices = {same}"
        )

    report = {
        "cases": rows,
        "comparisons": comparisons
    }

    path = args.out / "summary.json"

    path.write_text(
        json.dumps(report, indent=2) + "\n"
    )

    print()
    print("Structural index analysis only.")
    print("Report:", path)


if __name__ == "__main__":
    main()
