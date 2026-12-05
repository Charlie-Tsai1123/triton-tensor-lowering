#!/usr/bin/env python3
"""Inventory what remains between V5 Tensor SSA MLIR and builtin TFLite.

This counts operations; it does NOT attempt conversion, prove legalizability,
or infer runtime support. It is useful for prioritizing the next lowering.
"""
import argparse
import csv
from pathlib import Path
import re
from collections import Counter

KINDS = {
    'tensor_gather': r'\btensor\.gather\b',
    'tensor_generate': r'\btensor\.generate\b',
    'tensor_extract': r'\btensor\.extract\b',
    'tensor_insert_slice': r'\btensor\.(?:insert_slice|parallel_insert_slice)\b',
    'tensor_extract_slice': r'\btensor\.extract_slice\b',
    'linalg_generic': r'\blinalg\.generic\b',
    'linalg_reduce': r'\blinalg\.(?:reduce|pooling_nchw_max|pooling_nhwc_max)\b',
    'linalg_fill': r'\blinalg\.fill\b',
    'scf_forall': r'\bscf\.forall\b',
    'scf_for': r'\bscf\.for\b',
    'scf_if': r'\bscf\.if\b',
    'tt_program_id': r'\btt\.get_program_id\b',
    'tts_remaining_memory': r'\btts\.(?:load|store|gather|scatter|make_tptr|unstructured_atomic_rmw)\b',
    'pointer_types': r'!tt\.ptr<',
    'arg_bridges': r'tts\.arg_to_tensor_bridge',
}


def count_ops(text):
    # Normalize module comments for correct op counts.
    text = re.sub(r'//[^\n]*', '', text)
    return {name: len(re.findall(pattern, text)) for name, pattern in KINDS.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--audit', type=Path, default=Path('results/qwen_metadata/upstream_first_gather_v5'))
    ap.add_argument('--out', type=Path)
    args = ap.parse_args()
    cases = sorted(args.audit.glob('[0-9][0-9]_*/07_final_abi.mlir'))
    if not cases:
        raise SystemExit(f'No final IR files found in: {args.audit}')
    status_lookup = {}
    csv_path = args.audit / 'coverage.csv'
    if csv_path.is_file():
        with csv_path.open() as f:
            status_lookup = {r['variant']: r['status'] for r in csv.DictReader(f)}
    rows = []
    for file in cases:
        ops = count_ops(file.read_text())
        row = {'case': file.parent.name[:2], 'variant': file.parent.name,
               'status': status_lookup.get(file.parent.name, 'UNKNOWN'), **ops}
        rows.append(row)
    out = args.out or args.audit / 'tflite_conversion_gaps.csv'
    with out.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print('V5 → TFLite gap inventory (counts, not convertibility):')
    print('Cases:', len(rows))
    for key in KINDS:
        total = sum(row[key] for row in rows)
        affected = sum(row[key] > 0 for row in rows)
        print(f'  {key:25} {total:4d} op(s) in {affected:2d} case(s)')
    print('Saved:', out)


if __name__ == '__main__':
    main()
