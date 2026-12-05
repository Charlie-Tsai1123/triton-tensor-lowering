#!/usr/bin/env python3
"""Survey V5 whole-grid Qwen patterns.

This performs conservative structural analysis only.
It does not rewrite MLIR or prove numerical equivalence.
"""

import argparse
import csv
import json
import re
from pathlib import Path

CASES = (0, 1, 4, 7, 16, 18)
SSA = r'%[-\w.]+'


def count(text, pattern):
    return len(re.findall(pattern, text))


def make_expr_map(text):
    constants = {}
    operations = {}

    for m in re.finditer(
        rf'(?m)^\s*({SSA})\s*=\s*arith\.constant\s+'
        rf'(-?\d+)\s*:\s*(?:index|i\d+)\b',
        text
    ):
        constants[m.group(1)] = int(m.group(2))

    for m in re.finditer(
        rf'(?m)^\s*({SSA})\s*=\s*arith\.'
        rf'(index_cast|index_castui|extsi|extui|trunci|'
        rf'addi|subi|muli)\s+({SSA})'
        rf'(?:\s*,\s*({SSA}))?',
        text
    ):
        operations[m.group(1)] = (
            m.group(2), m.group(3), m.group(4)
        )

    return constants, operations


def affine_of(name, iterator, constants, operations,
              visiting=None):
    """Return (coefficient_of_pid, constant), if recognized."""

    if visiting is None:
        visiting = set()

    if re.fullmatch(r'-?\d+', name):
        return (0, int(name))

    if name == iterator:
        return (1, 0)

    if name in constants:
        return (0, constants[name])

    if name in visiting or name not in operations:
        return None

    visiting = visiting | {name}
    op, lhs, rhs = operations[name]

    a = affine_of(
        lhs, iterator, constants, operations, visiting
    )

    if a is None:
        return None

    if op in (
        'index_cast', 'index_castui',
        'extsi', 'extui', 'trunci'
    ):
        return a

    if rhs is None:
        return None

    b = affine_of(
        rhs, iterator, constants, operations, visiting
    )

    if b is None:
        return None

    if op == 'addi':
        return (a[0] + b[0], a[1] + b[1])

    if op == 'subi':
        return (a[0] - b[0], a[1] - b[1])

    if op == 'muli':
        if a[0] == 0:
            return (a[1] * b[0], a[1] * b[1])
        if b[0] == 0:
            return (b[1] * a[0], b[1] * a[1])

    return None


def inspect_file(path, case):
    text = path.read_text()

    grid_pattern = (
        rf'\bscf\.forall\s*\(\s*({SSA})\s*\)'
        rf'\s*in\s*\(\s*(\d+)\s*\)'
    )

    insert_pattern = (
        rf'\btensor\.parallel_insert_slice\s+({SSA})'
        rf'\s+into\s+({SSA})'
        rf'\s*\[\s*({SSA}|-?\d+)\s*\]'
        rf'\s*\[\s*(\d+)\s*\]'
        rf'\s*\[\s*(\d+)\s*\]'
    )

    grids = list(re.finditer(grid_pattern, text))
    inserts = list(re.finditer(insert_pattern, text))

    result = re.search(
        r'\bfunc\.func\b[\s\S]*?\)\s*->\s*'
        r'tensor<(\d+)x[^>]+>',
        text
    )

    output_elements = (
        int(result.group(1)) if result else None
    )

    constants, operations = make_expr_map(text)

    func = re.search(
        r'func\.func\s+(?:public\s+)?@([\w.$-]+)',
        text
    )

    gather_count = count(
        text, r'\btensor\.gather\b'
    )

    row = {
        'case': f'{case:02d}',
        'file': str(path),
        'function': func.group(1) if func else 'UNKNOWN',
        'forall': count(text, r'\bscf\.forall\s*\('),
        'tensor_gather': gather_count,
        'insert_slice': count(
            text, r'\btensor\.parallel_insert_slice\b'
        ),
        'linalg_generic': count(
            text, r'\blinalg\.generic\b'
        ),
        'unlowered_memory': count(
            text,
            r'\btts\.(?:gather|scatter|load|store|make_tptr)\b'
        ),
        'pointer_abi': count(
            text, r'!tt\.ptr<'
        ),
        'output_elements': output_elements,
        'grid_upper': None,
        'block_size': None,
        'offset_expr': None,
        'coverage_arithmetic': 'UNKNOWN',
        'category': 'UNKNOWN',
    }

    if len(grids) == 1 and len(inserts) == 1:
        iterator = grids[0].group(1)
        bound = int(grids[0].group(2))

        insertion = inserts[0]

        offset_ssa = insertion.group(3)
        block = int(insertion.group(4))
        stride = int(insertion.group(5))

        affine = affine_of(
            offset_ssa, iterator,
            constants, operations
        )

        row['grid_upper'] = bound
        row['block_size'] = block
        row['offset_expr'] = str(affine)

        if (
            affine == (block, 0)
            and stride == 1
            and output_elements is not None
            and bound * block == output_elements
        ):
            row['coverage_arithmetic'] = 'MATCH'

        elif affine is not None and output_elements is not None:
            row['coverage_arithmetic'] = 'MISMATCH'

    if (
        row['forall'] == 1
        and row['insert_slice'] == 1
        and row['unlowered_memory'] == 0
    ):
        if gather_count:
            row['category'] = 'GATHER_CANDIDATE'
        else:
            row['category'] = 'POINTWISE_OR_OTHER'

    return row, text


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        '--audit',
        type=Path,
        default=Path(
            'results/qwen_metadata/upstream_first_gather_v5'
        )
    )

    parser.add_argument(
        '--out',
        type=Path,
        default=Path(
            'results/qwen_metadata/whole_grid_patterns_v6'
        )
    )

    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    rows = []

    for case in CASES:
        files = sorted(
            args.audit.glob(
                f'{case:02d}_*/07_final_abi.mlir'
            )
        )

        if len(files) != 1:
            raise SystemExit(
                f'Case {case:02d}: expected one IR, '
                f'found {len(files)}'
            )

        row, source = inspect_file(files[0], case)
        rows.append(row)

        # Retain relevant SSA calculations for inspection.
        key = re.compile(
            r'\b(?:scf\.forall|tensor\.gather|'
            r'tensor\.parallel_insert_slice|'
            r'linalg\.generic|linalg\.transpose|'
            r'arith\.(?:muli|addi|subi|remsi|'
            r'divsi|index_cast)|tensor\.expand_shape)\b'
        )

        focus = [
            f'{i:4d}: {line}'
            for i, line in enumerate(
                source.splitlines(), 1
            )
            if key.search(line)
        ]

        (args.out / f'case_{case:02d}_focus.txt').write_text(
            '\n'.join(focus) + '\n'
        )

    with (args.out / 'summary.csv').open(
        'w', newline=''
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=list(rows[0])
        )
        writer.writeheader()
        writer.writerows(rows)

    (args.out / 'summary.json').write_text(
        json.dumps(rows, indent=2) + '\n'
    )

    print(
        'CASE  CATEGORY             GRID  BLOCK  '
        'OUTPUT    COVERAGE  GATHER'
    )

    for r in rows:
        print(
            f"{r['case']:>4}  "
            f"{r['category']:<20} "
            f"{str(r['grid_upper']):>4} "
            f"{str(r['block_size']):>6} "
            f"{str(r['output_elements']):>7} "
            f"{r['coverage_arithmetic']:<9} "
            f"{r['tensor_gather']:>6}"
        )

    print()
    print('Structural analysis only; not numerical proof.')
    print('CSV:', args.out / 'summary.csv')
    print('Focus IR:', args.out / 'case_XX_focus.txt')


if __name__ == '__main__':
    main()
