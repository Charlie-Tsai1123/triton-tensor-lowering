#!/usr/bin/env python3
"""Observe embedding contracts in an original Qwen GPU wrapper execution."""
import ast
import hashlib
import json
from types import SimpleNamespace
import sys

import torch

from qwen_embedding_litert import (
    ROOT, CASES, ROWS, WIDTH, VOCAB, abi, check_launch,
    load_wrapper, wrapper_path,
)


def main():
    opts = SimpleNamespace(wrapper=None)
    path = wrapper_path(opts)
    raw = path.read_bytes()
    tree = ast.parse(raw.decode())
    expected = {}
    for case, (name, *_) in CASES.items():
        sites = sorted(n.lineno for n in ast.walk(tree)
                       if isinstance(n, ast.Call)
                       and isinstance(n.func, ast.Attribute)
                       and n.func.attr == 'run'
                       and isinstance(n.func.value, ast.Name)
                       and n.func.value.id == name)
        if len(sites) != 1:
            raise ValueError(f'case_{case}: expected one static site, found {sites}')
        expected[case] = sites

    out = ROOT / 'results/qwen_wrapper_alias'
    out.mkdir(parents=True, exist_ok=True)
    report = out / 'embedding_contract_report.json'
    report.unlink(missing_ok=True)
    mod = load_wrapper(opts)
    originals = {case: getattr(mod, spec[0]) for case, spec in CASES.items()}
    records = []
    success = False

    class GuardedKernel:
        def __init__(self, case):
            self.case = case

        def __getattr__(self, name):
            return getattr(originals[self.case], name)

        def run(self, *args, **kwargs):
            case = self.case
            dims, _ = abi(case)
            count = len(dims) + 1
            line = sys._getframe(1).f_lineno
            record = {'case': case, 'line': line, 'status': 'REJECT'}
            records.append(record)
            try:
                if line not in expected[case]:
                    raise ValueError(f'Unexpected launch site: {line}')
                if len(args) != count + 2 or tuple(args[count:]) != (ROWS, WIDTH):
                    raise ValueError('Unexpected launcher ABI or scalar arguments')
                buffers = args[:count]
                # Probe only: synchronize producer streams before reading token IDs.
                # This makes timing unsuitable for performance benchmarking.
                torch.cuda.synchronize(buffers[0].device)
                check_launch(case, buffers)
                ids = buffers[CASES[case][1]].detach().cpu()
                lo, hi = int(ids.min()), int(ids.max())
                record.update(status='PASS', pointer_args=count,
                              pairwise_checks=count * (count - 1) // 2,
                              min_index=lo, max_index=hi)
                print(f'case_{case} line {line}: contract PASS; '
                      f'{count} pointers; {record["pairwise_checks"]} pairs; '
                      f'indices=[{lo}, {hi}]', flush=True)
            except Exception as exc:
                record['reason'] = str(exc)
                print(f'case_{case}: REJECT: {exc}', flush=True)
                raise
            # Keep the original GPU execution; no LiteRT replacement here.
            return originals[case].run(*args, **kwargs)

    try:
        for case, spec in CASES.items():
            setattr(mod, spec[0], GuardedKernel(case))
        torch.manual_seed(2026)
        with torch.inference_mode():
            args = mod.get_args()
            print('Wrapper inputs:', len(args), flush=True)
            for arg in args:
                if isinstance(arg, torch.Tensor) and arg.is_floating_point():
                    arg.mul_(0.02)
            # Leave original synthetic integer inputs unchanged.
            outputs = mod.call(list(args))
            torch.cuda.synchronize()
        actual = {case: sorted(r['line'] for r in records if r['case'] == case)
                  for case in CASES}
        if actual != expected or any(r['status'] != 'PASS' for r in records):
            raise AssertionError(f'Unexpected observed launches: {actual}')
        success = True
    finally:
        for case, spec in CASES.items():
            setattr(mod, spec[0], originals[case])
        report.write_text(json.dumps({
            'status': 'PASS' if success else 'FAIL',
            'wrapper': str(path),
            'wrapper_sha256': hashlib.sha256(raw).hexdigest(),
            'input_kind': 'scaled synthetic benchmark, integer inputs unchanged',
            'index_range': [0, VOCAB - 1],
            'expected_sites': expected,
            'observed_launches': records,
            'total_pairwise_checks': sum(r.get('pairwise_checks', 0) for r in records),
            'kernel_replacement': False,
        }, indent=2) + '\n')
        print('Report:', report, flush=True)
    print(f'Embedding wrapper contract probe PASS: {len(records)}/4; '
          f'{sum(r["pairwise_checks"] for r in records)} pairwise checks')


if __name__ == '__main__':
    main()
