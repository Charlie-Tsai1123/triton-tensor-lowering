#!/usr/bin/env python3
"""Cases 16/18/20: export compiler-generated StableHLO and CPU validation.
Run each stage in its own Python environment. Finite score tests only.
The original Inductor launcher may select a different captured tile specialization.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import sys

from qwen_rmsnorm_litert import direct_export

ROOT = Path(__file__).resolve().parents[1]
KERNEL = ('triton_per_fused__softmax__to_copy_add_arange_bitwise_and_expand_index_le_'
          'lift_fresh_mul_new_ones_prepare_softmax_online_scalar_tensor_unsqueeze_view_where_2')
ROWS, WIDTH = 1792, 128
N = ROWS * WIDTH
ATOL, RTOL = 2e-4, 2e-3
TRIALS = ('all_valid', 'random_padding', 'left_padding', 'all_masked_random',
          'all_masked_zero', 'large_scores', 'nonbinary_int64_mask', 'single_valid_key')


def sha(b):
    return hashlib.sha256(b).hexdigest()


def save_json(p, data):
    p.write_text(json.dumps(data, indent=2) + '\n')


def adapt_ir(text):
    lines = text.strip().splitlines()
    if lines[0].strip() != 'module {' or lines[-1].strip() != '}':
        raise ValueError('Expected a single module')
    args = [r'%arg0: tensor<229376xf16>\s*\{[^{}]*\}',
            r'%arg1: tensor<128xi64>\s*\{[^{}]*\}',
            r'%arg2: i32\s*\{[^{}]*\}', r'%arg3: i32\s*\{[^{}]*\}']
    pat = (r'func\.func public @' + re.escape(KERNEL) + r'\(' + ', '.join(args)
           + r'\) -> tensor<229376xf16> attributes \{([^{}]*)\} \{')
    m = re.fullmatch(pat, lines[1].strip())
    if not m or not re.search(r'\btts\.assume_disjoint_args\b', m[1]):
        raise ValueError('Unexpected ABI or missing alias contract: ' + lines[1])
    body = '\n'.join(lines[2:])
    if re.search(r'%arg[23]\b', body):
        raise ValueError('Refusing to remove live launch dimension (or ambiguous local SSA name)')
    if len(re.findall(r'\bstablehlo\.reduce\b', body)) != 2:
        raise ValueError('Expected two reductions')
    lines[1] = '  func.func public @main(%arg0: tensor<229376xf16>, %arg1: tensor<128xi64>) -> tensor<229376xf16> {'
    return '\n'.join(lines) + '\n'


def legalize_maxnum_for_litert(text):
    """Narrow export-only rewrite of the exact recovered MaxNum region.

    With a -inf initial value, maxnum over a sequence equals maximum over
    the sequence with NaNs replaced by -inf (numeric value equivalence).
    Only the max reduction's input is changed, not the softmax numerator.
    """
    ssa = r'%[\w.$-]+'
    ty = f'tensor<{ROWS}x{WIDTH}xf32>'
    out_ty = f'tensor<{ROWS}xf32>'
    scalar = 'tensor<f32>'
    pattern = (
        rf'^(?P<indent>[ \t]*)(?P<result>{ssa}) = stablehlo\.reduce\('
        rf'(?P<src>{ssa}) init: (?P<init>{ssa})\) across dimensions = \[1\]'
        rf' : \({ty}, {scalar}\) -> {out_ty}[ \t]*\n'
        rf'[ \t]*reducer\((?P<lhs>{ssa}): {scalar}, (?P<rhs>{ssa}): {scalar}\)[ \t]*\{{\s*\n'
        rf'[ \t]*(?P<max>{ssa}) = stablehlo\.maximum (?P=lhs), (?P=rhs) : {scalar}\s*\n'
        rf'[ \t]*(?P<nan_rhs>{ssa}) = stablehlo\.compare\s+NE, (?P=rhs), (?P=rhs),\s+FLOAT : \({scalar}, {scalar}\) -> tensor<i1>\s*\n'
        rf'[ \t]*(?P<sel_rhs>{ssa}) = stablehlo\.select (?P=nan_rhs), (?P=lhs), (?P=max) : tensor<i1>, {scalar}\s*\n'
        rf'[ \t]*(?P<nan_lhs>{ssa}) = stablehlo\.compare\s+NE, (?P=lhs), (?P=lhs),\s+FLOAT : \({scalar}, {scalar}\) -> tensor<i1>\s*\n'
        rf'[ \t]*(?P<sel_lhs>{ssa}) = stablehlo\.select (?P=nan_lhs), (?P=rhs), (?P=sel_rhs) : tensor<i1>, {scalar}\s*\n'
        rf'[ \t]*stablehlo\.return (?P=sel_lhs) : {scalar}\s*\n'
        r'[ \t]*\}'
    )
    matches = list(re.finditer(pattern, text, re.M))
    if len(matches) != 1:
        raise ValueError(f'Expected exactly one canonical MaxNum reduction, found {len(matches)}; refusing rewrite')
    m = matches[0]
    init = m['init']
    # MLIR prints non-finite f32 constants in hexadecimal.
    const_pat = (rf'^[ \t]*{re.escape(init)} = stablehlo\.constant '
                 r'dense<(?:0[xX][fF][fF]800000|-inf)> : tensor<f32>[ \t]*$')
    if not re.search(const_pat, text[:m.start()], re.M):
        raise ValueError('MaxNum initializer is not a verified scalar f32 -inf')
    nan, neg, clean = ('%litert_maxnum_is_nan', '%litert_maxnum_neg_inf',
                       '%litert_maxnum_clean')
    if any(re.search(re.escape(v) + r'(?![\w.$-])', text) for v in (nan, neg, clean)):
        raise ValueError('Generated SSA name already in use')
    i, src, result = m['indent'], m['src'], m['result']
    pred_ty = f'tensor<{ROWS}x{WIDTH}xi1>'
    replacement = '\n'.join([
        f'{i}{nan} = stablehlo.compare NE, {src}, {src}, FLOAT : ({ty}, {ty}) -> {pred_ty}',
        f'{i}{neg} = stablehlo.broadcast_in_dim {init}, dims = [] : ({scalar}) -> {ty}',
        f'{i}{clean} = stablehlo.select {nan}, {neg}, {src} : {pred_ty}, {ty}',
        f'{i}{result} = stablehlo.reduce({clean} init: {init}) applies stablehlo.maximum across dimensions = [1] : ({ty}, {scalar}) -> {out_ty}',
    ])
    return text[:m.start()] + replacement + text[m.end():]


def export(a):
    d = a.out/'direct'/f'case_{a.case:02d}'
    d.mkdir(parents=True, exist_ok=True)
    for name in ('model.tflite', 'converted_tfl.mlir', 'export.json', 'validation.json', 'error.log', 'pre_legalization.mlir', 'export.mlir'):
        (d/name).unlink(missing_ok=True)
    try:
        original = a.ir.read_text()
        grid = {16: 1792, 18: 224, 20: 56}[a.case]
        if not re.search(r'\btts\.grid\s*=\s*array<i64:\s*' + str(grid) + r',\s*1,\s*1>', original.splitlines()[1]):
            raise ValueError(f'Case {a.case}: unexpected grid metadata')
        adapted = adapt_ir(original)
        (d/'pre_legalization.mlir').write_text(adapted)
        legalized = legalize_maxnum_for_litert(adapted)
        (d/'export.mlir').write_text(legalized)
        data = direct_export(legalized, d)
        converted = (d/'converted_tfl.mlir').read_text()
        if re.search(r'\b(?:stablehlo[._]reduce|vhlo\.reduce_v\d+)\b', converted, re.I):
            raise ValueError('Converter still emits a StableHLO reduce; inspect converted_tfl.mlir')
        if not re.search(r'\btfl\.reduce_max\b', converted):
            raise ValueError('Expected native tfl.reduce_max; inspect converted_tfl.mlir')
        if data[4:8] != b'TFL3':
            raise ValueError('Invalid FlatBuffer identifier')
        (d/'model.tflite').write_bytes(data)
        save_json(d/'export.json', dict(status='PASS', case=a.case, bytes=len(data), original_sha256=sha(original.encode()),
                                       adapted_sha256=sha(adapted.encode()), model_sha256=sha(data),
                                       legalized_sha256=sha(legalized.encode()),
                                       legalization='maxnum: NaN-to-negative-infinity before simple maximum reduction'))
        print(f'case_{a.case:02d}: maxnum legalized direct export PASS ({len(data)} bytes)')
    except Exception as e:
        (d/'error.log').write_text(str(e)+'\n')
        save_json(d/'export.json', dict(status='FAIL', error=str(e)))
        raise


def inputs(trial):
    import numpy as np
    rng = np.random.default_rng(20261206+trial)
    x = rng.normal(size=N).astype(np.float16)
    mask = np.ones(WIDTH, dtype=np.int64)
    if trial == 1:
        mask = rng.integers(0, 2, WIDTH, dtype=np.int64)
    elif trial == 2:
        mask[:64] = 0
    elif trial == 3:
        mask[:] = 0
    elif trial == 4:
        mask[:] = 0
        x[:] = 0
    elif trial == 5:
        x = rng.uniform(-60000, 60000, N).astype(np.float16)
    elif trial == 6:
        mask[::3] = -1
        mask[1::3] = 0
        mask[2::3] = 2**40
    elif trial == 7:
        mask[:] = 0
        mask[-1] = 1
    return x, mask


def numpy_reference(scores, mask):
    import numpy as np
    rows = np.arange(ROWS, dtype=np.int64)[:, None] % WIDTH
    cols = np.arange(WIDTH, dtype=np.int64)[None, :]
    valid = (cols <= rows) & (mask[None, :] != 0)
    bias = np.where(valid, np.float32(0), np.float32(-65504))
    z = scores.astype(np.float32).reshape(ROWS, WIDTH) * np.float32(0.125) + bias
    ex = np.exp(z - np.max(z, axis=1, keepdims=True))
    return (ex / np.sum(ex, axis=1, keepdims=True, dtype=np.float32)).astype(np.float16).reshape(-1)


def measure(got, expected):
    import numpy as np
    for v in (got, expected):
        if v.shape != (N,) or v.dtype != np.float16 or not np.isfinite(v).all():
            raise ValueError(f'Unexpected/nonfinite output: {v.shape}, {v.dtype}')
    a, b = got.astype(np.float32), expected.astype(np.float32)
    diff = np.abs(a-b)
    return dict(max_abs=float(diff.max()), mean_abs=float(diff.mean()),
                bit_mismatches=int(np.count_nonzero(got.view(np.uint16)!=expected.view(np.uint16))),
                outside_tolerance=int(np.count_nonzero(diff > ATOL + RTOL*np.abs(b))),
                max_row_sum_error=float(np.max(np.abs(a.reshape(ROWS, WIDTH).sum(axis=1)-1))))


def check_launch(scores, mask):
    import torch
    for t, n, dtype in ((scores, N, torch.float16), (mask, WIDTH, torch.int64)):
        if not t.is_cuda or t.numel()!=n or t.dtype!=dtype or not t.is_contiguous():
            raise ValueError('Unexpected launch ABI')
    if scores.device != mask.device:
        raise ValueError('Device mismatch')
    a,b = scores.data_ptr(), mask.data_ptr()
    if a < b+mask.numel()*mask.element_size() and b < a+scores.numel()*scores.element_size():
        raise ValueError('Overlapping score/mask buffers')


def reference(a):
    import numpy as np
    import torch
    wrapper = a.wrapper
    if wrapper is None:
        report = json.loads((ROOT/'results/softmax_grid_probe/grid_report.json').read_text())
        wrapper = ROOT/report['wrapper']
    spec = importlib.util.spec_from_file_location('softmax_original_wrapper', wrapper)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    kernel = getattr(mod, KERNEL)
    d = a.out/'reference'/'case_16'
    d.mkdir(parents=True, exist_ok=True)
    (d/'reference.json').unlink(missing_ok=True)
    results = []
    with torch.inference_mode():
        for i, name in enumerate(TRIALS):
            x,m = inputs(i)
            gx,gm = torch.from_numpy(x.copy()).cuda(), torch.from_numpy(m.copy()).cuda()
            check_launch(gx,gm)
            kernel.run(gx,gm,ROWS,WIDTH,stream=torch.cuda.current_stream(gx.device).cuda_stream)
            torch.cuda.synchronize(gx.device)
            gpu = gx.cpu().numpy().copy()
            expected = numpy_reference(x,m)
            stats = measure(gpu,expected)
            results.append(dict(trial=i, name=name, **stats))
            np.savez(d/f'trial_{i:02d}.npz', arg0=x,arg1=m,gpu=gpu,numpy=expected)
            print(f'{name}: GPU vs NumPy {json.dumps(stats)}', flush=True)
    ok = all(not r['outside_tolerance'] for r in results)
    save_json(d/'reference.json', dict(status='PASS' if ok else 'FAIL', wrapper=str(wrapper),
              wrapper_sha256=sha(wrapper.read_bytes()), tile_forced=False, finite_scores_only=True, trials=results))
    print('GPU reference', 'PASS' if ok else 'FAIL')
    return ok


def verify(a):
    import numpy as np
    from ai_edge_litert.interpreter import Interpreter
    d = a.out/'direct'/f'case_{a.case:02d}'
    ref = a.out/'reference'/'case_16'
    if json.loads((ref/'reference.json').read_text())['status']!='PASS':
        raise ValueError('GPU reference did not pass')
    model = d/'model.tflite'
    exported = json.loads((d/'export.json').read_text())
    if exported.get('status') != 'PASS' or exported.get('case', 16) != a.case or exported.get('model_sha256') != sha(model.read_bytes()):
        raise ValueError('Missing or mismatched successful export report')
    it = Interpreter(model_path=str(model),num_threads=1)
    it.allocate_tensors()
    ins, outs = it.get_input_details(), it.get_output_details()
    if len(ins)!=2 or len(outs)!=1:
        raise ValueError('Wrong input/output count')
    for detail,name,n,dt in zip(ins, ('arg0','arg1'), (N,WIDTH), (np.float16,np.int64)):
        if detail['name']!=name or tuple(detail['shape'])!=(n,) or detail['dtype']!=dt:
            raise ValueError(f'Unexpected positional input ABI: {detail}')
    if tuple(outs[0]['shape'])!=(N,) or outs[0]['dtype']!=np.float16:
        raise ValueError(f'Unexpected output ABI: {outs[0]}')
    results=[]
    for i,name in enumerate(TRIALS):
        with np.load(ref/f'trial_{i:02d}.npz') as data:
            for detail,key in zip(ins,('arg0','arg1')):
                it.set_tensor(detail['index'],data[key])
            it.invoke()
            y=it.get_tensor(outs[0]['index'])
            stats=dict(trial=i,name=name,gpu=measure(y,data['gpu']),numpy=measure(y,data['numpy']))
        results.append(stats)
        print(json.dumps(stats),flush=True)
    ok=all(not r[k]['outside_tolerance'] for r in results for k in ('gpu','numpy'))
    save_json(d/'validation.json',dict(status='PASS' if ok else 'FAIL',atol=ATOL,rtol=RTOL,
              model_sha256=sha(model.read_bytes()),case=a.case,reference_case=16,
              reference_sha256=sha((ref/'reference.json').read_bytes()),
              gpu_tile_forced=False,finite_scores_only=True,trials=results))
    print(f'case_{a.case:02d}: numerical', 'PASS' if ok else 'FAIL')
    return ok


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['export','reference','verify'])
    p.add_argument('--case', type=int, choices=(16,18,20), default=16)
    p.add_argument('--ir',type=Path)
    p.add_argument('--out',type=Path,default=ROOT/'results/softmax_litert')
    p.add_argument('--wrapper',type=Path)
    a=p.parse_args()
    if a.stage == 'reference' and a.case != 16:
        p.error('reference is shared, run with --case 16 only; GPU tile is not forced')
    if a.ir is None:
        a.ir = ROOT / 'results' / 'softmax_recovery_test' / f'case_{a.case:02d}' / '09_stablehlo.mlir'
    sys.exit(1 if globals()[a.stage](a) is False else 0)

if __name__=='__main__':
    main()
