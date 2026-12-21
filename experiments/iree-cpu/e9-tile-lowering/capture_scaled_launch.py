#!/usr/bin/env python3
"""E9.7: capture actual launch metadata, not TTIR argument numbering.
The capture helper supports contiguous, nonempty CPU tensors; the example
launch is the existing Scaled GEMM benchmark configuration.
"""
import argparse
import hashlib
import inspect
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import torch
import triton
import triton.language as tl


def capture(kernel, grid, args, kwargs, backend_options):
    sig = inspect.signature(kernel.fn)
    bound = sig.bind(*args, **kwargs)
    bound.apply_defaults()
    records = []
    intervals = []
    for i, (name, value) in enumerate(bound.arguments.items()):
        p = sig.parameters[name]
        constexpr = p.annotation is tl.constexpr or i in getattr(kernel, 'constexprs', ())
        rec = {'source_arg_index': i, 'name': name, 'constexpr': constexpr}
        if isinstance(value, torch.Tensor):
            if value.device.type != 'cpu' or not value.is_contiguous() or value.numel() == 0:
                raise ValueError(f'{name}: requires nonempty contiguous CPU tensor')
            start = value.data_ptr()
            size = value.numel() * value.element_size()
            if start == 0:
                raise ValueError(f'{name}: null data pointer')
            intervals.append((name, start, start + size))
            rec.update(kind='tensor', shape=list(value.shape), strides=list(value.stride()),
                       dtype=str(value.dtype), device=str(value.device),
                       storage_offset=value.storage_offset(), element_bytes=value.element_size(),
                       nonnull=True, contiguous=True)
        elif isinstance(value, (int, bool, float)):
            rec.update(kind='scalar', value=value)
        elif value is None:
            rec.update(kind='none', value=None)
        elif constexpr:
            rec.update(kind='constexpr', value=str(value))
        else:
            raise TypeError(f'{name}: unsupported argument type {type(value)}')
        records.append(rec)
    overlaps = [(a[0], b[0]) for a, b in itertools.combinations(intervals, 2)
                if max(a[1], b[1]) < min(a[2], b[2])]
    if overlaps:
        raise ValueError(f'overlapping tensor ranges: {overlaps}')
    grid = tuple(int(x) for x in grid)
    if not (1 <= len(grid) <= 3 and all(x > 0 for x in grid)):
        raise ValueError(f'invalid launch grid: {grid}')
    source = inspect.getsource(kernel.fn)
    return {'kernel': kernel.fn.__name__, 'kernel_source_sha256': hashlib.sha256(source.encode()).hexdigest(),
            'grid': list(grid) + [1] * (3 - len(grid)),
            'arguments': records, 'backend_options': backend_options,
            'host_contracts': {'contiguous_nonempty_cpu_tensors': True,
                               'disjoint_tensor_byte_ranges_at_capture': True}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--kernel-dir', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--bm', type=int, default=32)
    p.add_argument('--bn', type=int, default=128)
    p.add_argument('--bk', type=int, default=32)
    a = p.parse_args()
    if min(a.bm, a.bn, a.bk) <= 0:
        raise ValueError('block sizes must be positive')
    sys.path.insert(0, str(a.kernel_dir.resolve()))
    from vllm_scaled_kernel import scaled_mm_kernel
    triton.runtime.driver.set_active_to_cpu()
    torch.set_num_threads(8)
    A, B, SA, SB, Bias = [torch.from_numpy(np.load(a.data / f'i8_{name}.npy', allow_pickle=False))
                         for name in ('A', 'B', 'SA', 'SB', 'Bias')]
    M, K = A.shape
    K2, N = B.shape
    if K != K2 or A.dtype != torch.int8 or B.dtype != torch.int8:
        raise ValueError('incompatible INT8 matrices')
    if SA.shape != (M,) or SB.shape != (N,) or Bias.shape != (N,):
        raise ValueError('this harness requires per-row/column scale and non-null bias')
    if any(x.dtype != torch.float32 for x in (SA, SB, Bias)):
        raise ValueError('this harness requires FP32 scales and bias')
    if M % a.bm or N % a.bn or K % a.bk:
        raise ValueError('E9 full-tile configuration required')
    C = torch.empty((M, N), dtype=torch.float32)
    grid = (triton.cdiv(M, a.bm) * triton.cdiv(N, a.bn),)
    args = (A, B, SA, SB, C, Bias, M, N, K, *A.stride(), *B.stride(), *C.stride(), tl.int32)
    kwargs = dict(BLOCK_SIZE_M=a.bm, BLOCK_SIZE_N=a.bn, BLOCK_SIZE_K=a.bk,
                  BLOCK_SIZE_SCALE_A=a.bm, BLOCK_SIZE_SCALE_B=a.bn, USE_TD=False, B_T=False)
    options = {'num_cpu_threads': 8}
    meta = capture(scaled_mm_kernel, grid, args, kwargs, options)
    compiled = scaled_mm_kernel[grid](*args, **kwargs, **options)
    ref = torch.from_numpy(np.load(a.data / 'i8_Ref.npy', allow_pickle=False))
    if C.shape != ref.shape or C.dtype != ref.dtype or not torch.allclose(C, ref, rtol=1e-4, atol=1e-4):
        raise RuntimeError('captured launch failed correctness check')
    ttir = compiled.asm['ttir']
    meta['ttir_sha256'] = hashlib.sha256(ttir.encode()).hexdigest()
    meta['triton_version'] = triton.__version__
    a.output.mkdir(parents=True, exist_ok=True)
    (a.output / 'captured.ttir').write_text(ttir)
    (a.output / 'launch.json').write_text(json.dumps(meta, indent=2) + '\n')
    print('Correct: True')
    print('Grid:', meta['grid'])
    for r in meta['arguments']:
        print(r['source_arg_index'], r['name'], r.get('shape', r.get('value')), r.get('strides', ''))
    print('Wrote', a.output / 'captured.ttir', 'and', a.output / 'launch.json')


if __name__ == '__main__':
    main()
