#!/usr/bin/env python3
"""Validate compiler-generated single-output Qwen RMSNorm kernels.

Run export with the chosen converter Python, reference with Inductor Python,
and verify with LiteRT runtime Python. No hand-written model is exported.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
ROWS, WIDTH = 128, 896
N = ROWS * WIDTH
# (kernel suffix, number of residual operands, in-place output)
CASES = {'04': (10, 3, False), '06': (11, 4, False),
         '11': (9, 2, False), '13': (13, 2, True)}
PREFIX = 'triton_per_fused__to_copy__unsafe_view_add_mean_mul_pow_rsqrt_'
ATOL, RTOL = 2e-4, 2e-3


def sizes(case):
    return [N] * CASES[case][1] + [WIDTH]


def adapt_ir(text, case):
    suffix, _, inplace = CASES[case]
    dims = sizes(case)
    original_dims = dims + ([] if inplace else [N])
    lines = text.strip().splitlines()
    if not lines or lines[0].strip() != 'module {' or lines[-1].strip() != '}':
        raise ValueError('Unexpected module structure')
    args = [rf'%arg{i}: tensor<{n}xf16>\s*\{{[^{{}}]*\}}'
            for i, n in enumerate(original_dims)]
    args += [rf'%arg{i}: i32\s*\{{[^{{}}]*\}}'
             for i in range(len(original_dims), len(original_dims) + 2)]
    pattern = (rf'func\.func public @{PREFIX}{suffix}\(' + ', '.join(args)
               + rf'\) -> tensor<{N}xf16> attributes \{{[^{{}}]*\}} \{{')
    if not re.fullmatch(pattern, lines[1].strip()):
        raise ValueError('Unexpected original ABI: ' + lines[1])
    body = '\n'.join(lines[2:])
    for i in range(len(dims), len(original_dims) + 2):
        if re.search(rf'%arg{i}\b', body):
            raise ValueError(f'Refusing to remove live argument %arg{i}')
    args = ', '.join(f'%arg{i}: tensor<{n}xf16>' for i, n in enumerate(dims))
    lines[1] = f'  func.func public @main({args}) -> tensor<{N}xf16> {{'
    return '\n'.join(lines) + '\n'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def direct_export(adapted, dst):
    from litert_converter.mlir import ir, passmanager
    from litert_converter.mlir._mlir_libs import converter_api_ext as api
    ctx = ir.Context()
    api.prepare_mlir_context(ctx)
    with ctx:
        module = ir.Module.parse(adapted)
        if not module.operation.verify():
            raise ValueError('Input verification failed')
        config = api.ConvertToTFLConfig()
        pm = passmanager.PassManager()
        api.run_convert_to_tfl_passes(module, pm, config)
        pm.run(module.operation)
        (dst / 'converted_tfl.mlir').write_text(str(module))
        return bytes(api.export_flatbuffer_to_bytes(module.operation))


def savedmodel_export(adapted, dst, case):
    os.environ.setdefault('CUDA_VISIBLE_DEVICES', '-1')
    from mlir import ir
    from mlir.dialects import stablehlo, func  # keep MLIR import before TF
    import tensorflow as tf
    from mlir.stablehlo.savedmodel.stablehlo_to_tf_saved_model import (
        InputLocation, stablehlo_to_tf_saved_model,
    )
    dims = sizes(case)
    saved = dst / 'saved_model'
    with ir.Context() as ctx:
        stablehlo.register_dialect(ctx)
        module = ir.Module.parse(adapted)
        if not module.operation.verify():
            raise ValueError('Input verification failed')
        stablehlo_to_tf_saved_model(
            module, saved_model_dir=str(saved),
            input_locations=[InputLocation.input_arg(position=i) for i in range(len(dims))],
            state_dict={}, target_version='1.8.5')
    restored = tf.saved_model.load(str(saved))
    class NamedABI(tf.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model

        @tf.function(input_signature=[tf.TensorSpec([n], tf.float16, name=f'arg{i}')
                                      for i, n in enumerate(dims)])
        def run(self, *args):
            result = self.model.f(*args)
            if isinstance(result, (list, tuple)):
                if len(result) != 1:
                    raise ValueError('Expected one output')
                result = result[0]
            return {'y': result}
    named = NamedABI(restored)
    path = dst / 'named_saved_model'
    tf.saved_model.save(named, str(path), signatures={'serving_default': named.run.get_concrete_function()})
    converter = tf.lite.TFLiteConverter.from_saved_model(str(path))
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
    converter.allow_custom_ops = False
    return converter.convert()


def export(args):
    report = {}
    for case in args.cases:
        dst = args.out / args.backend / f'case_{case}'
        dst.mkdir(parents=True, exist_ok=True)
        model = dst / 'model.tflite'
        model.unlink(missing_ok=True)
        try:
            src = args.ir_dir / f'case_{case}' / '09_stablehlo.mlir'
            adapted = adapt_ir(src.read_text(), case)
            (dst / 'export.mlir').write_text(adapted)
            data = (direct_export(adapted, dst) if args.backend == 'direct'
                    else savedmodel_export(adapted, dst, case))
            if data[4:8] != b'TFL3':
                raise ValueError('Missing TFL3 identifier')
            model.write_bytes(data)
            report[case] = {'status': 'PASS', 'bytes': len(data),
                            'ir_sha256': sha(adapted.encode()), 'model_sha256': sha(data)}
            print(f'case_{case}: {args.backend} export PASS ({len(data)} bytes)', flush=True)
        except Exception as exc:
            report[case] = {'status': 'FAIL', 'error': str(exc)}
            traceback.print_exc()
    (args.out / args.backend / 'export.json').write_text(json.dumps(report, indent=2) + '\n')
    return all(v['status'] == 'PASS' for v in report.values())


def numpy_reference(inputs):
    import numpy as np
    x = inputs[0].astype(np.float32).reshape(ROWS, WIDTH)
    for a in inputs[1:-1]:
        x = x + a.astype(np.float32).reshape(ROWS, WIDTH)
    mean = np.sum(x * x, axis=1, keepdims=True, dtype=np.float32) / np.float32(WIDTH)
    factor = np.float32(1) / np.sqrt(mean + np.float32(1e-6))
    return (inputs[-1].astype(np.float32) * (x * factor)).astype(np.float16).reshape(-1)


def measure(got, expected):
    import numpy as np
    for x in (got, expected):
        if x.shape != (N,) or x.dtype != np.float16 or not np.isfinite(x).all():
            raise ValueError(f'Invalid/nonfinite output: {x.shape}, {x.dtype}')
    a, b = got.astype(np.float32), expected.astype(np.float32)
    diff = np.abs(a - b)
    return {'max_abs': float(diff.max()), 'mean_abs': float(diff.mean()),
            'bit_mismatches': int(np.count_nonzero(got.view(np.uint16) != expected.view(np.uint16))),
            'outside_tolerance': int(np.count_nonzero(diff > ATOL + RTOL * np.abs(b)))}


def reference(args):
    import numpy as np
    import torch
    wrapper = args.wrapper
    if wrapper is None:
        report = ROOT / 'dumps/inductor/qwen05b_annotated_grid/annotation_report.json'
        wrapper = ROOT / json.loads(report.read_text())['wrapper']
    spec = importlib.util.spec_from_file_location('rmsnorm_original_wrapper', wrapper)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    ok = True
    for case in args.cases:
        suffix, _, inplace = CASES[case]
        kernel = getattr(mod, PREFIX + str(suffix))
        dst = args.out / 'reference' / f'case_{case}'
        dst.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(2026 + int(case))
        for trial in range(args.rounds):
            scale = (0.1, 1., 3., 0.001, 0., 1.)[trial % 6]
            inputs = [(rng.normal(size=n) * scale * (1 + i * 0.2)).astype(np.float16)
                      for i, n in enumerate(sizes(case)[:-1])]
            inputs.append(rng.normal(1., 0.3, size=WIDTH).astype(np.float16))
            g = [torch.from_numpy(x.copy()).cuda() for x in inputs]
            y = g[0] if inplace else torch.full((N,), float('nan'), device=g[0].device, dtype=torch.float16)
            launch = g if inplace else g + [y]
            kernel.run(*launch, ROWS, WIDTH, stream=torch.cuda.current_stream(g[0].device).cuda_stream)
            torch.cuda.synchronize(g[0].device)
            gpu = y.cpu().numpy()
            expected = numpy_reference(inputs)
            stats = measure(gpu, expected)
            print(f'case_{case} trial {trial} GPU vs NumPy: {json.dumps(stats)}', flush=True)
            ok &= stats['outside_tolerance'] == 0
            np.savez(dst / f'trial_{trial:02d}.npz', gpu=gpu, numpy=expected,
                     **{f'arg{i}': x for i, x in enumerate(inputs)})
    return ok


def verify(args):
    import numpy as np
    from ai_edge_litert.interpreter import Interpreter
    report = {'backend': args.backend, 'atol': ATOL, 'rtol': RTOL, 'cases': {}}
    ok = True
    for case in args.cases:
        dst = args.out / args.backend / f'case_{case}'
        results = []
        try:
            model = dst / 'model.tflite'
            interpreter = Interpreter(model_path=str(model), num_threads=1)
            interpreter.allocate_tensors()
            names = [f'arg{i}' for i in range(len(sizes(case)))]
            signatures = interpreter.get_signature_list()
            matches = [k for k, sig in signatures.items()
                       if set(sig['inputs']) == set(names) and len(sig['outputs']) == 1]
            if len(matches) == 1:
                runner = interpreter.get_signature_runner(matches[0])
                details = [runner.get_input_details()[name] for name in names]
                outname = signatures[matches[0]]['outputs'][0]
                def run(inputs):
                    return runner(**dict(zip(names, inputs)))[outname]
                abi = 'named signature'
            elif args.backend == 'direct':
                # Direct FlatBuffer positional ABI: use subgraph input order,
                # never sort tensor indices or infer order from equal shapes.
                details = interpreter.get_input_details()
                outputs = interpreter.get_output_details()
                if len(outputs) != 1:
                    raise ValueError('Expected a single output')
                def run(inputs):
                    for detail, value in zip(details, inputs):
                        interpreter.set_tensor(detail['index'], value)
                    interpreter.invoke()
                    return interpreter.get_tensor(outputs[0]['index'])
                abi = 'subgraph positional input order'
            else:
                raise ValueError(f'Expected named signature, got {signatures}')
            if len(details) != len(names):
                raise ValueError('Incorrect input count')
            for d, n in zip(details, sizes(case)):
                if tuple(d['shape']) != (n,) or d['dtype'] != np.float16:
                    raise ValueError(f'Unexpected input ABI: {d}')
            print(f'case_{case}: {abi}: {[d["name"] for d in details]}', flush=True)
            for trial in range(args.rounds):
                with np.load(args.out / 'reference' / f'case_{case}' / f'trial_{trial:02d}.npz') as data:
                    output = run([data[name] for name in names])
                    gpu = measure(output, data['gpu'])
                    numpy = measure(output, data['numpy'])
                results.append({'trial': trial, 'gpu': gpu, 'numpy': numpy})
                print(f'case_{case} trial {trial}: {json.dumps(results[-1])}', flush=True)
            passed = all(not x[k]['outside_tolerance'] for x in results for k in ('gpu', 'numpy'))
            report['cases'][case] = {'status': 'PASS' if passed else 'FAIL', 'abi': abi,
                                     'model_sha256': sha(model.read_bytes()), 'trials': results}
            print(f'case_{case}: numerical {"PASS" if passed else "FAIL"}', flush=True)
            ok &= passed
        except Exception as exc:
            traceback.print_exc()
            report['cases'][case] = {'status': 'FAIL', 'error': str(exc), 'trials': results}
            ok = False
    (args.out / args.backend / 'validation.json').write_text(json.dumps(report, indent=2) + '\n')
    return ok


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=['export', 'reference', 'verify'])
    p.add_argument('--backend', choices=['direct', 'savedmodel'], default='direct')
    p.add_argument('--cases', nargs='+', choices=CASES, default=list(CASES))
    p.add_argument('--out', type=Path, default=ROOT / 'results/rmsnorm_litert')
    p.add_argument('--ir-dir', type=Path, default=ROOT / 'results/rmsnorm_recovery_test')
    p.add_argument('--wrapper', type=Path)
    p.add_argument('--rounds', type=int, default=6)
    args = p.parse_args()
    if args.rounds < 1:
        p.error('--rounds must be positive')
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / args.backend).mkdir(exist_ok=True)
    sys.exit(0 if globals()[args.stage](args) else 1)


if __name__ == '__main__':
    main()
