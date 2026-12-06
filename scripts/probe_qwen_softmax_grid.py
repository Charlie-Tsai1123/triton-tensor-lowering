#!/usr/bin/env python3
"""Infer and probe static full-tile softmax launch geometry (not a semantic proof)."""
from pathlib import Path
import argparse
import json
import os
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts/metadata'))
from annotate_inductor_ttir_with_grid import get_sig_span, inject_grid, read_wrapper


def infer(text, calls):
    sig = get_sig_span(text)
    if sig is None:
        raise ValueError('missing function signature')
    name, start, end = sig
    args = text[start:end]
    body = text[end:]

    def require(pattern):
        m = re.search(pattern, body)
        if m is None:
            raise ValueError(f'missing TTIR pattern: {pattern}')
        return m

    def scalar(arg):
        m = re.search(rf'%{arg}\s*:\s*i32\b', args)
        if m is None or not calls:
            raise ValueError(f'missing scalar argument or launch: {arg}')
        i = len(re.findall(r'%[\w.$]+\s*:', args[:m.start()]))
        vals = {c[i] if i < len(c) else None for c in calls}
        if len(vals) != 1 or type(next(iter(vals))) is not int or next(iter(vals)) <= 0:
            raise ValueError(f'nonstatic launch dimension: {arg}: {vals}')
        return next(iter(vals))

    rows, width = scalar('xnumel'), scalar('r0_numel')
    if re.findall(r'tt\.get_program_id\s+([xyz])\b', body) != ['x'] or 'tt.get_num_programs' in body:
        raise ValueError('expected only one x program ID')
    require(r'%xoffset\s*=\s*tt\.get_program_id x : i32')
    require(rf'%r0_index\s*=\s*tt\.make_range\s*\{{end = {width} : i32, start = 0 : i32\}} : tensor<{width}xi32>')
    if re.findall(r'"tt\.reduce"[^\n]*axis\s*=\s*(\d+)\s*:', body) != ['1','1']:
        raise ValueError('expected two axis-1 reductions')
    if not re.search(r'\barith\.maxnumf\b', body):
        raise ValueError('expected maxnum reduction')
    tile = re.search(r'%xindex\s*=\s*tt\.make_range\s*\{end = (\d+) : i32, start = 0 : i32\}', body)
    if tile is None:
        b = 1
        require(rf'%xmask\s*=\s*arith\.constant {rows} : i32')
        require(r'arith\.cmpi slt, %xoffset, %xmask : i32')
        require(rf'%c{width}_i32\s*=\s*arith\.constant {width} : i32')
        require(rf'arith\.muli %xoffset, %c{width}_i32 : i32')
    else:
        b = int(tile.group(1))
        require(rf'%c{b}_i32\s*=\s*arith\.constant {b} : i32')
        require(rf'%xoffset_1\s*=\s*arith\.muli %xoffset, %c{b}_i32 : i32')
        require(rf'%xindex_2\s*=\s*tt\.expand_dims %xindex \{{axis = 1 : i32\}} : tensor<{b}xi32> -> tensor<{b}x1xi32>')
        require(rf'%xindex_3\s*=\s*tt\.splat %xoffset_1 : i32 -> tensor<{b}x1xi32>')
        require(rf'%xindex_4\s*=\s*arith\.addi %xindex_3, %xindex_2 : tensor<{b}x1xi32>')
        require(rf'%xmask\s*=\s*arith\.constant dense<{rows}> : tensor<{b}x1xi32>')
        require(rf'arith\.cmpi slt, %xindex_4, %xmask : tensor<{b}x1xi32>')
        require(rf'%cst_0\s*=\s*arith\.constant dense<{width}> : tensor<{b}x1xi32>')
        require(rf'arith\.muli %xindex_4, %cst_0 : tensor<{b}x1xi32>')
    if b <= 0 or b & (b - 1) or width & (width - 1) or rows % b or rows * width > 2**31-1:
        raise ValueError('unsupported full-tile geometry')
    # Layout and operation legality must still be checked by downstream passes.
    ptr_args = re.findall(r'tts\.parent_shape = array<i64: (\d+)>', args)
    if ptr_args != [str(rows*width), str(width)]:
        raise ValueError(f'unexpected flattened storage shapes: {ptr_args}')
    return dict(kernel=name, rows=rows, width=width, xblock=b, grid=[rows//b,1,1], launches=len(calls))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ttir-root', type=Path, default=ROOT/'dumps/inductor/qwen05b_annotated_grid_v2')
    p.add_argument('--out', type=Path, default=ROOT/'results/softmax_grid_probe')
    p.add_argument('--annotate-only', action='store_true')
    a = p.parse_args()
    report = json.loads((a.ttir_root/'annotation_report.json').read_text())
    wrapper = ROOT / report['wrapper']
    scan = read_wrapper(wrapper)
    files = sorted(a.ttir_root.rglob('*.ttir'))
    cases = [(i, f) for i,f in enumerate(files, 1) if 'softmax' in f.name]
    if [i for i,_ in cases] != [16,18,20]:
        raise ValueError(f'unexpected audit ordering: {cases}')
    tsopt = os.environ.get('TSOPT', str(Path.home()/'workspace/triton-ratio/triton/build/cmake.linux-x86_64-cpython-3.14/third_party/triton_shared/tools/triton-shared-opt/triton-shared-opt'))
    stages = [
        ('01_structured', ['--triton-to-structured']),
        ('02_midopt', ['--canonicalize','--cse']),
        ('03_unstructured', ['--triton-to-unstructured']),
        ('04_linalg', ['--triton-arith-to-linalg=pids-to-func-args=false tt-to-func-func=false']),
        ('05_structured_tensor', ['--structured-to-tensor']),
        ('06_unstructured_tensor', ['--unstructured-to-tensor']),
        ('07_final_abi', ['--arg-to-tensor','--canonicalize','--cse']),
        ('08_whole_grid_tensor', ['--whole-grid-to-tensor','--canonicalize','--cse']),
    ]
    results = []
    a.out.mkdir(parents=True, exist_ok=True)
    for i,f in cases:
        d = a.out / f'case_{i:02d}'
        d.mkdir(parents=True, exist_ok=True)
        text = f.read_text()
        name = get_sig_span(text)[0]
        rec = infer(text, scan.launch_scalar_args.get(name, []))
        rec.update(case=i, input=str(f), launch_lines=scan.launch_lines[name])
        annotated, err = inject_grid(text, rec['grid'][0])
        if err:
            raise ValueError(err)
        src = d/'00_annotated.ttir'
        src.write_text(annotated)
        print(f'case_{i:02d}: GRID {rec["grid"]}; XBLOCK={rec["xblock"]}; wrapper sites={rec["launches"]}', flush=True)
        if not a.annotate_only:
            for stage,flags in stages:
                (d/f'{stage}.mlir').unlink(missing_ok=True)
                (d/f'{stage}.log').unlink(missing_ok=True)
            for stage,flags in stages:
                dst = d/f'{stage}.mlir'
                proc = subprocess.run([tsopt, str(src), *flags, '--verify-each','-o',str(dst)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                (d/f'{stage}.log').write_text(proc.stdout)
                if proc.returncode or not dst.is_file():
                    rec['failed_stage'] = stage
                    print(f'  FAIL {stage}: {proc.stdout[:500]}')
                    break
                src = dst
            else:
                ir = src.read_text()
                rec['remaining'] = {s: ir.count(s) for s in ['tt.func','!tt.ptr','tt.get_program_id','scf.for ','scf.forall','linalg.reduce','arith.maxnumf']}
                rec['pointer_and_pid_free'] = not any(rec['remaining'][s] for s in ['tt.func','!tt.ptr','tt.get_program_id'])
                print('  remaining:', rec['remaining'], flush=True)
        results.append(rec)
    (a.out/'grid_report.json').write_text(json.dumps({'wrapper':str(wrapper),'geometry_inferred_not_measured':True,'cases':results}, indent=2)+'\n')


if __name__ == '__main__':
    main()
