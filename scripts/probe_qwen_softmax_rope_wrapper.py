#!/usr/bin/env python3
"""Observe softmax and RoPE wrapper ABI/alias contracts, without replacing kernels."""
import ast
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
import itertools
import torch
from qwen_softmax_litert import KERNEL as SOFTMAX, check_launch

ROOT = Path(__file__).resolve().parents[1]
ROPE = "triton_poi_fused__to_copy_add_bmm_cat_clone_expand_mul_neg_slice_transpose_unsqueeze_view_1"
SPECS = {
    "softmax": (SOFTMAX, ((229376, torch.float16), (128, torch.int64)), (1792, 128)),
    "rope": (ROPE, ((114688, torch.float16), (32, torch.float32),
                    (16384, torch.float16), (114688, torch.float16),
                    (114688, torch.float16)), (114688,)),
}

def check_buffers(buffers, specs):
    if len(buffers) != len(specs):
        raise ValueError("Wrong pointer count")
    ranges = []
    for t, (n, dtype) in zip(buffers, specs):
        if (not isinstance(t, torch.Tensor) or not t.is_cuda
            or t.numel() != n or t.dtype != dtype or not t.is_contiguous()):
            raise ValueError("Unexpected pointer ABI")
        if t.device != buffers[0].device:
            raise ValueError("Device mismatch")
        start = t.data_ptr()
        ranges.append((start, start + n*t.element_size()))
    for i, j in itertools.combinations(range(len(ranges)), 2):
        a,b = ranges[i], ranges[j]
        if a[0] < b[1] and b[0] < a[1]:
            raise ValueError(f"Overlapping byte ranges: arg{i}, arg{j}")
    return len(ranges)*(len(ranges)-1)//2

def main():
    metadata = json.loads((ROOT/"dumps/inductor/qwen05b_annotated_grid_v2/annotation_report.json").read_text())
    path = ROOT / metadata["wrapper"]
    raw = path.read_bytes()
    tree = ast.parse(raw.decode())
    expected = {}
    for kind,(name,_,_) in SPECS.items():
        expected[kind] = sorted(n.lineno for n in ast.walk(tree)
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
            and n.func.attr == "run" and isinstance(n.func.value, ast.Name)
            and n.func.value.id == name)
        if len(expected[kind]) != 24:
            raise ValueError(f"{kind}: expected 24 static sites, got {expected[kind]}")
    out = ROOT/"results/qwen_wrapper_alias/softmax_rope_contract_report.json"
    out.parent.mkdir(parents=True,exist_ok=True)
    out.unlink(missing_ok=True)
    spec = importlib.util.spec_from_file_location("softmax_rope_wrapper",path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    originals = {kind:getattr(mod, data[0]) for kind,data in SPECS.items()}
    records = []
    success = False
    class Guarded:
        def __init__(self,kind):
            self.kind=kind
        def __getattr__(self,name):
            return getattr(originals[self.kind],name)
        def run(self,*args,**kwargs):
            kind=self.kind
            _, bufferspec, scalars=SPECS[kind]
            count=len(bufferspec)
            line=sys._getframe(1).f_lineno
            rec=dict(kind=kind,line=line,status="REJECT")
            records.append(rec)
            try:
                if line not in expected[kind] or len(args)!=count+len(scalars) or tuple(args[count:])!=scalars:
                    raise ValueError("Unexpected launch site or scalar ABI")
                pairs=check_buffers(args[:count],bufferspec)
                if kind=="softmax":
                    check_launch(*args[:count])
                rec.update(status="PASS",pairwise_checks=pairs,
                           shapes=[list(t.shape) for t in args[:count]],
                           strides=[list(t.stride()) for t in args[:count]])
                print(f"{kind} line {line}: contract PASS; {pairs} pairs",flush=True)
            except Exception as exc:
                rec["reason"]=str(exc)
                raise
            return originals[kind].run(*args,**kwargs)
    try:
        for kind,(name,_,_) in SPECS.items():
            setattr(mod,name,Guarded(kind))
        torch.manual_seed(2026)
        with torch.inference_mode():
            args=mod.get_args()
            for arg in args:
                if isinstance(arg,torch.Tensor) and arg.is_floating_point():
                    arg.mul_(0.02)
            outputs=mod.call(list(args))
            torch.cuda.synchronize()
        for kind in SPECS:
            observed=sorted(r["line"] for r in records if r["kind"]==kind and r["status"]=="PASS")
            if observed!=expected[kind]:
                raise ValueError(f"{kind}: observed sites differ: {observed}")
        success=True
    finally:
        for kind,(name,_,_) in SPECS.items():
            setattr(mod,name,originals[kind])
        out.write_text(json.dumps(dict(status="PASS" if success else "FAIL",
            wrapper=str(path), wrapper_sha256=hashlib.sha256(raw).hexdigest(),
            input_kind="scaled synthetic benchmark, integer inputs unchanged",
            expected_sites=expected, observed_launches=records,
            pairwise_checks=sum(r.get("pairwise_checks",0) for r in records),
            kernel_replacement=False, tile_forced=False),indent=2)+"\n")
        print("Report:",out,flush=True)
    print(f"PASS: {len(records)}/48 launches; {sum(r['pairwise_checks'] for r in records)} pairwise checks")

if __name__=="__main__":
    main()
