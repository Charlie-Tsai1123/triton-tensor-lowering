#!/usr/bin/env python3
"""Export the generated N3 StableHLO to SavedModel/TFLite; validate captured data.

Run using the project's .venv-stablehlo interpreter. The only IR edit is
renaming the public entry to @main; no computation is manually rewritten.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ir", type=Path, default=Path("lowering/08_stablehlo.mlir"))
    p.add_argument("--data", type=Path, default=Path("."))
    p.add_argument("--out", type=Path, required=True)
    a=p.parse_args()
    os.environ.setdefault("CUDA_VISIBLE_DEVICES","-1")
    # This import order is required by the existing project's TF/MLIR wheels.
    from mlir import ir
    from mlir.dialects import stablehlo, func  # noqa: F401
    import tensorflow as tf
    import numpy as np
    from mlir.stablehlo.savedmodel.stablehlo_to_tf_saved_model import (
        InputLocation, stablehlo_to_tf_saved_model,
    )

    x=np.load(a.data/"x.npy",allow_pickle=False)
    refs={k:np.load(a.data/n,allow_pickle=False) for k,n in
          [("pytorch","reference.npy"),("triton_cpu","triton_output.npy")]}
    assert x.shape==(16,4096) and x.dtype==np.float16 and np.isfinite(x).all()
    assert all(r.shape==(16,2048) and r.dtype==np.float16 and np.isfinite(r).all()
               for r in refs.values())
    src=a.ir.read_text()
    # Verify pure function and exact ABI. No hand-authored computational IR.
    header=r"func\.func (?:public )?@run_kernel\(%\w+: tensor<16x4096xf16>\) -> tensor<16x2048xf16> \{"
    assert len(re.findall(header,src))==1 and len(re.findall(r"\bfunc\.func\b",src))==1, "Unexpected entry ABI"
    adapted,n=re.subn(r"@run_kernel(?=\()", "@main",src)
    assert n==1
    a.out.mkdir(parents=True,exist_ok=False)
    (a.out/"export.mlir").write_text(adapted)
    report={"source_ir_sha256":hashlib.sha256(a.ir.read_bytes()).hexdigest(),
            "tensorflow":tf.__version__,"validation":{}}
    def compare(label, got):
        got=np.asarray(got)
        assert got.shape==(16,2048) and got.dtype==np.float16, f"{label}: wrong ABI {got.shape} {got.dtype}"
        assert np.isfinite(got).all(), f"{label}: nonfinite"
        stats={}
        for k,ref in refs.items():
            delta=np.abs(got.astype(np.float32)-ref.astype(np.float32))
            ok=bool(np.allclose(got,ref,rtol=2e-3,atol=2e-4))
            stats[k]={"max_abs":float(delta.max()),"mean_abs":float(delta.mean()),"correct":ok}
            print(label,k,json.dumps(stats[k]),flush=True)
            assert ok,label+" vs "+k
        report["validation"][label]=stats

    with ir.Context() as ctx:
        stablehlo.register_dialect(ctx)
        m=ir.Module.parse(adapted)
        assert m.operation.verify()
        def walk(op):
            name=op.name
            assert name in ("builtin.module","func.func","func.return") or name.startswith("stablehlo."), name
            for region in op.regions:
                for block in region.blocks:
                    for child in block.operations:
                        walk(child.operation)
        walk(m.operation)
        stablehlo_to_tf_saved_model(
            m, saved_model_dir=str(a.out/"saved_model"),
            input_locations=[InputLocation.input_arg(position=0)],
            state_dict={}, target_version="1.8.5",
        )
    print("SavedModel export: PASS",flush=True)
    restored=tf.saved_model.load(str(a.out/"saved_model"))
    def unwrap(result):
        if isinstance(result,(tuple,list)):
            assert len(result)==1
            return result[0]
        if isinstance(result,dict):
            assert len(result)==1
            return next(iter(result.values()))
        return result
    compare("saved_model",unwrap(restored.f(tf.convert_to_tensor(x))).numpy())

    class NamedABI(tf.Module):
        def __init__(self,model):
            super().__init__()
            self.model=model
        @tf.function(input_signature=[tf.TensorSpec([16,4096],tf.float16,name="x")])
        def run(self,x):
            return {"y":unwrap(self.model.f(x))}
    named=NamedABI(restored)
    saved=a.out/"named_saved_model"
    tf.saved_model.save(named,str(saved),signatures={"serving_default":named.run.get_concrete_function()})
    converter=tf.lite.TFLiteConverter.from_saved_model(str(saved))
    converter.target_spec.supported_ops=[tf.lite.OpsSet.TFLITE_BUILTINS]
    converter.allow_custom_ops=False
    data=converter.convert()
    model=a.out/"model.tflite"
    model.write_bytes(data)
    print("TFLite BUILTINS export: PASS",len(data),"bytes",flush=True)
    # No default delegate: numerical validation exercises the built-in CPU kernels.
    interpreter=tf.lite.Interpreter(
        model_content=data,num_threads=1,
        experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES,
    )
    interpreter.allocate_tensors()
    inputs=interpreter.get_input_details()
    outputs=interpreter.get_output_details()
    assert len(inputs)==len(outputs)==1
    assert tuple(inputs[0]["shape"])==x.shape and inputs[0]["dtype"]==np.float16
    assert tuple(outputs[0]["shape"])==(16,2048) and outputs[0]["dtype"]==np.float16
    print("Input:",inputs[0]["name"],inputs[0]["shape"],inputs[0]["dtype"],flush=True)
    print("Output:",outputs[0]["name"],outputs[0]["shape"],outputs[0]["dtype"],flush=True)
    ops=[op["op_name"] for op in interpreter._get_ops_details()]
    print("TFLite operations:",ops,flush=True)
    interpreter.set_tensor(inputs[0]["index"],x)
    interpreter.invoke()
    y=interpreter.get_tensor(outputs[0]["index"])
    compare("tflite_cpu",y)
    np.save(a.out/"host_output.npy",y)
    # benchmark_model on Android needs raw little-endian FP16, not a .npy header.
    x.astype("<f2").tofile(a.out/"x.bin")
    report.update({"model_bytes":len(data),"ops":ops,"input_name":inputs[0]["name"],
                   "input_shape":x.shape,"output_name":outputs[0]["name"],
                   "output_shape":(16,2048),"status":"PASS"})
    (a.out/"report.json").write_text(json.dumps(report,indent=2)+"\n")
    print("Export and numerical validation: PASS",flush=True)

if __name__=="__main__":
    main()
