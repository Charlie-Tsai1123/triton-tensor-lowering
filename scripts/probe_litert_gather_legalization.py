#!/usr/bin/env python3
"""Isolate backend Gather workarounds; no changes to recovered Qwen IR."""
import argparse
from pathlib import Path
from qwen_rmsnorm_litert import direct_export

ROOT = Path(__file__).resolve().parents[1] / 'results/litert_gather_legalization'
MODES = ('i16_control', 'stablehlo_bitcast', 'tfl_bitcast', 'fp32_promote')


def make_ir(mode):
    input_ty = 'i16' if mode == 'i16_control' else 'f16'
    internal_ty = 'f32' if mode == 'fp32_promote' else 'i16'
    before, after = '', ''
    table, result = '%table', '%g'
    if mode != 'i16_control':
        op = {'stablehlo_bitcast': 'stablehlo.bitcast_convert',
              'tfl_bitcast': 'tfl.bitcast',
              'fp32_promote': 'stablehlo.convert'}[mode]
        before = (f'    %bits = "{op}"(%table) : '
                  f'(tensor<32x8xf16>) -> tensor<32x8x{internal_ty}>\n')
        after = (f'    %out = "{op}"(%g) : '
                 f'(tensor<4x8x{internal_ty}>) -> tensor<4x8xf16>\n')
        table, result = '%bits', '%out'
    return f'''module {{
  func.func public @main(%table: tensor<32x8x{input_ty}>, %indices: tensor<4x1xi64>) -> tensor<4x8x{input_ty}> {{
{before}    %g = "stablehlo.gather"({table}, %indices) <{{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1, 8>}}> : (tensor<32x8x{internal_ty}>, tensor<4x1xi64>) -> tensor<4x8x{internal_ty}>
{after}    return {result} : tensor<4x8x{input_ty}>
  }}
}}
'''


def export():
    for mode in MODES:
        dst = ROOT / mode
        dst.mkdir(parents=True, exist_ok=True)
        for name in ('model.tflite', 'converted_tfl.mlir', 'export_error.log'):
            (dst / name).unlink(missing_ok=True)
        text = make_ir(mode)
        (dst / 'input.mlir').write_text(text)
        try:
            data = direct_export(text, dst)
            if data[4:8] != b'TFL3':
                raise ValueError('Missing TFL3 identifier')
            (dst / 'model.tflite').write_bytes(data)
            print(f'{mode}: EXPORT PASS ({len(data)} bytes)', flush=True)
        except Exception as exc:
            (dst / 'export_error.log').write_text(str(exc))
            print(f'{mode}: EXPORT FAIL: {exc}', flush=True)


def verify():
    import numpy as np
    from ai_edge_litert.interpreter import Interpreter
    # All FP16 bit patterns, including signed zero and subnormals. For
    # FP32 promotion restrict to finite values (NaN payloads need not survive).
    patterns = np.arange(65536, dtype=np.uint16)
    finite = patterns[np.isfinite(patterns.view(np.float16))]
    rng = np.random.default_rng(2026)
    for mode in MODES:
        dst = ROOT / mode
        model = dst / 'model.tflite'
        if not model.exists():
            print(f'{mode}: RUNTIME SKIP (export failed or not run)')
            continue
        try:
            interpreter = Interpreter(model_path=str(model), num_threads=1)
            interpreter.allocate_tensors()
            ins, outs = interpreter.get_input_details(), interpreter.get_output_details()
            assert len(ins) == 2 and len(outs) == 1
            table_in, = [d for d in ins if tuple(d['shape']) == (32, 8)]
            index_in, = [d for d in ins if tuple(d['shape']) == (4, 1)]
            ty = np.int16 if mode == 'i16_control' else np.float16
            assert table_in['dtype'] == ty and index_in['dtype'] == np.int64
            assert outs[0]['dtype'] == ty and tuple(outs[0]['shape']) == (4, 8)
            total = 0
            for trial in range(4):
                pool = finite if mode == 'fp32_promote' else patterns
                bits = rng.choice(pool, size=(32, 8)).astype(np.uint16)
                bits[0, :] = [0, 0x8000, 1, 0x8001, 0x3c00, 0xbc00, 0x7bff, 0xfbff]
                if mode != 'fp32_promote':
                    bits[-1, :4] = [0x7c00, 0xfc00, 0x7e01, 0xfe02]
                table = bits.view(ty)
                ids = np.array([[31], [0], [31], [trial+1]], dtype=np.int64)
                interpreter.set_tensor(table_in['index'], table)
                interpreter.set_tensor(index_in['index'], ids)
                interpreter.invoke()
                got = interpreter.get_tensor(outs[0]['index']).view(np.uint16)
                expected = bits[ids[:,0]]
                mismatch = int(np.count_nonzero(got != expected))
                total += mismatch
                print(f'{mode} trial {trial}: bit mismatches={mismatch}/{expected.size}', flush=True)
            if total:
                raise AssertionError(f'{total} bit mismatches')
            print(f'{mode}: RUNTIME PASS (128/128 bitwise equal)', flush=True)
            print('  Ops:', [d['op_name'] for d in interpreter._get_ops_details()])
        except Exception as exc:
            print(f'{mode}: RUNTIME FAIL: {exc}', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('stage', choices=('export', 'verify'))
    args = p.parse_args()
    globals()[args.stage]()
