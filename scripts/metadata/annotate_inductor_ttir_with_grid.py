#!/usr/bin/env python3
"""Proof-of-concept: annotate TorchInductor TTIR args and simple pointwise and static row-reduction grids.

Reads output_code.py statically (does NOT import/execute it). For now, it annotates
only dense row-major contiguous, offset-0 tensor arguments, which the current
StructuredToTensor pass can represent as rank-1 physical storage tensors.

Usage:
  python annotate_inductor_ttir.py --wrapper path/output_code.py \
      --ttir-dir path/dumps --out-dir path/annotated
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Layout:
    shape: tuple[int, ...]
    strides: tuple[int, ...]
    offset: int = 0
    base: str = ""

    @property
    def contiguous(self) -> bool:
        expected = 1
        for size, stride in zip(reversed(self.shape), reversed(self.strides)):
            if size > 1 and stride != expected:
                return False
            expected *= size
        return bool(self.shape) and len(self.shape) == len(self.strides) and all(x > 0 for x in self.shape)

    @property
    def numel(self) -> int:
        return math.prod(self.shape)


def const(node: ast.AST):
    try:
        return ast.literal_eval(node)
    except (ValueError, TypeError, SyntaxError, RecursionError):
        return None


def ident(node: ast.AST) -> str | None:
    return node.id if isinstance(node, ast.Name) else None


def call_name(node: ast.Call) -> str:
    f = node.func
    if isinstance(f, ast.Name):
        return f.id
    if isinstance(f, ast.Attribute):
        return f.attr
    return ""


def as_ints(node: ast.AST) -> tuple[int, ...] | None:
    value = const(node)
    if not isinstance(value, (tuple, list)) or not value:
        return None
    if not all(type(x) is int for x in value):
        return None
    return tuple(value)


def parse_layout(shape_node: ast.AST, stride_node: ast.AST, base: str, offset: int = 0) -> Layout | None:
    shape, strides = as_ints(shape_node), as_ints(stride_node)
    if shape is None or strides is None or len(shape) != len(strides):
        return None
    return Layout(shape, strides, offset, base)


class ScanRunner(ast.NodeVisitor):
    def __init__(self):
        self.layouts: dict[str, Layout] = {}
        self.launches: dict[str, list[tuple[Layout | None, ...]]] = {}
        self.launch_lines: dict[str, list[int]] = {}
        self.launch_scalar_args: dict[str, list[tuple[int | None, ...]]] = {}

    def visit_Assign(self, node: ast.Assign) -> None:
        if len(node.targets) != 1 or not isinstance(node.targets[0], ast.Name):
            return
        target = node.targets[0].id
        value = node.value
        if isinstance(value, ast.Name) and value.id in self.layouts:
            self.layouts[target] = self.layouts[value.id]
            return
        if not isinstance(value, ast.Call):
            return
        name = call_name(value)
        args = value.args
        if name in {"empty_strided_cuda", "empty_strided", "empty_strided_cpu"} and len(args) >= 2:
            layout = parse_layout(args[0], args[1], target)
            if layout:
                self.layouts[target] = layout
        elif name == "reinterpret_tensor" and len(args) >= 4:
            base_name = ident(args[0]); offset = const(args[3])
            if base_name is not None and type(offset) is int:
                base_layout = self.layouts.get(base_name)
                # Conservative: offset 0 is the only fully supported case here.
                layout = parse_layout(args[1], args[2], base_layout.base if base_layout else base_name, offset)
                if layout:
                    self.layouts[target] = layout

    def visit_Expr(self, node: ast.Expr) -> None:
        if not isinstance(node.value, ast.Call):
            return
        call = node.value
        name = call_name(call)
        args = call.args
        if name == "assert_size_stride" and len(args) >= 3:
            variable = ident(args[0])
            if variable:
                layout = parse_layout(args[1], args[2], variable)
                if layout:
                    self.layouts[variable] = layout
        elif name == "assert_size_stride_grouped" and len(args) >= 3:
            variables = args[0].elts if isinstance(args[0], (ast.Tuple, ast.List)) else []
            shapes = args[1].elts if isinstance(args[1], (ast.Tuple, ast.List)) else []
            strides = args[2].elts if isinstance(args[2], (ast.Tuple, ast.List)) else []
            if len(variables) == len(shapes) == len(strides):
                for var, shape, stride in zip(variables, shapes, strides):
                    variable = ident(var)
                    if variable:
                        layout = parse_layout(shape, stride, variable)
                        if layout:
                            self.layouts[variable] = layout
        elif name == "run" and isinstance(call.func, ast.Attribute):
            kernel = ident(call.func.value)
            if kernel:
                self.launches.setdefault(kernel, []).append(
                    tuple(self.layouts.get(ident(arg)) if ident(arg) is not None else None for arg in args)
                )
                self.launch_lines.setdefault(kernel, []).append(node.lineno)
                self.launch_scalar_args.setdefault(kernel, []).append(
                    tuple(v if type(v) is int else None for v in (const(arg) for arg in args))
                )


def read_wrapper(wrapper: Path) -> ScanRunner:
    source = wrapper.read_text()
    tree = ast.parse(source, filename=str(wrapper))
    scanner = ScanRunner()
    # Only scan call() of the generated Runner class; other functions may
    # contain unrelated allocations and calls.
    found = False
    for stmt in tree.body:
        if isinstance(stmt, ast.ClassDef) and stmt.name == "Runner":
            for method in stmt.body:
                if isinstance(method, (ast.FunctionDef, ast.AsyncFunctionDef)) and method.name == "call":
                    for sub in method.body:
                        scanner.visit(sub)
                    found = True
    if not found:
        raise RuntimeError("Cannot find Runner.call() in TorchInductor output_code.py")
    return scanner


FUNC_RE = re.compile(r'\btt\.func\s+(?:public\s+)?@(?P<name>[\w.$-]+)\s*\(')
ARG_RE = re.compile(
    r'(?P<all>%(?P<name>[\w.$]+)\s*:\s*!tt\.ptr<[^>]+>(?:\s*\{(?P<attrs>[^{}]*)\})?)'
)


def get_sig_span(text: str):
    m = FUNC_RE.search(text)
    if not m:
        return None
    # Args can contain `loc()` nesting, so find the matching `)`.
    start = m.end(); depth = 1; quote = False; escaped = False
    for i in range(start, len(text)):
        c = text[i]
        if quote:
            if escaped:
                escaped = False
            elif c == "\\":
                escaped = True
            elif c == '"':
                quote = False
        elif c == '"':
            quote = True
        elif c == '(':
            depth += 1
        elif c == ')':
            depth -= 1
            if depth == 0:
                return m.group('name'), start, i
    return None


def fmt_array(values: tuple[int, ...]) -> str:
    return 'array<i64: ' + ', '.join(str(x) for x in values) + '>'


def annotate(text: str, calls: list[tuple[Layout | None, ...]]) -> tuple[str, list[dict], str | None]:
    match = get_sig_span(text)
    if match is None:
        return text, [], 'tt.func signature not found'
    _, start, end = match
    sig = text[start:end]
    ptrs = list(ARG_RE.finditer(sig))
    if not ptrs:
        return text, [], 'no pointer arguments'
    annotations = []
    for m in ptrs:
        # Non-constexpr TTIR arguments align with corresponding positional run args.
        # Count *all* SSA arguments before this one, not only the pointer arguments.
        preceding = sig[:m.start()]
        arg_index = len(re.findall(r'%[\w.$]+\s*:', preceding))
        layouts = []
        for call in calls:
            layout = call[arg_index] if arg_index < len(call) else None
            if layout is None:
                return text, [], f'{m.group("name")}: missing wrapper layout at arg {arg_index}'
            layouts.append(layout)
        if not layouts:
            return text, [], 'no wrapper launches found'
        layout = layouts[0]
        if any((x.shape, x.strides, x.offset) != (layout.shape, layout.strides, layout.offset) for x in layouts[1:]):
            return text, [], f'{m.group("name")}: conflicting layouts across launches'
        if layout.offset != 0:
            return text, [], f'{m.group("name")}: nonzero storage offset not supported yet'
        if not layout.contiguous:
            return text, [], f'{m.group("name")}: noncontiguous layout {layout.shape} / {layout.strides}'
        annotations.append((m, layout))

    rewritten = sig
    report = []
    for m, layout in reversed(annotations):
        metadata = [
            'tts.parent_shape = ' + fmt_array((layout.numel,)),
            'tts.parent_strides = ' + fmt_array((1,)),
            'tts.logical_shape = ' + fmt_array(layout.shape),
            'tts.logical_strides = ' + fmt_array(layout.strides),
        ]
        original = m.group('all')
        existing = m.group('attrs')
        if existing is not None:
            # No duplication on repeated invocation.
            if 'tts.parent_shape' in existing:
                return text, [], f'{m.group("name")}: argument already annotated'
            modified = original[:original.rfind('}')] + ', ' + ', '.join(metadata) + '}'
        else:
            modified = original + ' {' + ', '.join(metadata) + '}'
        rewritten = rewritten[:m.start()] + modified + rewritten[m.end():]
        report.append({
            'argument': m.group('name'), 'shape': layout.shape,
            'strides': layout.strides, 'flattened_numel': layout.numel,
            'offset': layout.offset, 'source_buffer': layout.base,
        })
    return text[:start] + rewritten + text[end:], list(reversed(report)), None



def infer_pointwise_grid(ttir: str, scalar_launches: list[tuple[int | None, ...]]) -> tuple[int | None, str]:
    """Infer static Grid1D for a *simple* TorchInductor pointwise kernel.

    Uses the literal xnumel in the actual wrapper .run() call and the
    XBLOCK multiplication with tt.get_program_id x in the particular TTIR
    specialization. Does NOT guess grids for reductions/other kernels.
    """
    sig_data = get_sig_span(ttir)
    if sig_data is None:
        return None, 'cannot parse TTIR function signature'
    kernel, start, end = sig_data
    if not kernel.startswith('triton_poi_'):
        return None, 'not a pointwise kernel (grid inference intentionally disabled)'
    sig = ttir[start:end]
    xm = re.search(r'%xnumel\s*:\s*i(?:32|64)\b', sig)
    if xm is None:
        return None, 'no scalar xnumel argument'
    xnumel_index = len(re.findall(r'%[\w.$]+\s*:', sig[:xm.start()]))
    numels = set()
    for call in scalar_launches:
        numel = call[xnumel_index] if xnumel_index < len(call) else None
        if numel is None or numel <= 0:
            return None, 'xnumel not available as a positive literal from wrapper launch'
        numels.add(numel)
    if len(numels) != 1:
        return None, 'conflicting xnumel values across launches'
    xnumel = next(iter(numels))

    # Match SSA values, not merely a random 1024 constant elsewhere in IR.
    ssa = r'%[\w.$]+'
    pid_ops = re.findall(r'(' + ssa + r')\s*=\s*tt\.get_program_id\s+x\s*:', ttir)
    if len(pid_ops) != 1:
        return None, 'expected one tt.get_program_id x'
    pid = re.escape(pid_ops[0])
    offset_mul = re.findall(
        r'(' + ssa + r')\s*=\s*arith\.muli\s+(?:' + pid + r'\s*,\s*(' + ssa + r')|(' + ssa + r')\s*,\s*' + pid + r')\s*:',
        ttir,
    )
    if len(offset_mul) != 1:
        return None, 'cannot identify unique program_id * XBLOCK offset'
    _, rhs_a, rhs_b = offset_mul[0]
    block_var = rhs_a or rhs_b
    cm = re.search(re.escape(block_var) + r'\s*=\s*arith\.constant\s+(\d+)\s*:\s*i\d+', ttir)
    if cm is None:
        return None, 'could not resolve XBLOCK constant'
    xblock = int(cm.group(1))
    if xblock <= 0 or xblock & (xblock - 1):
        return None, 'invalid non-power-of-two XBLOCK'
    # Current StructuredToTensor rejects masked accesses. Only emit grid when
    # all programs have a full unmasked tile (no tail block).
    if xnumel % xblock != 0:
        return None, 'partial final tile: masked grid lowering not supported by current pass'
    grid = xnumel // xblock
    return grid, f'xnumel={xnumel}, XBLOCK={xblock}'


def infer_row_reduction_grid(ttir: str, scalar_launches: list[tuple[int | None, ...]]) -> tuple[int | None, str]:
    """Infer Grid1D for a static, single-row persistent reduction specialization.

    This is a launch-geometry inference, not a proof of memory or reduction
    legality. The downstream passes must still prove those properties.
    Refuse other TTIR forms rather than assume a launch configuration.
    """
    sig_data = get_sig_span(ttir)
    if sig_data is None:
        return None, 'cannot parse TTIR function signature'
    kernel, start, end = sig_data
    if not kernel.startswith('triton_per_'):
        return None, 'not a persistent reduction kernel'
    sig = ttir[start:end]

    def scalar(name):
        m = re.search(rf'%{name}\s*:\s*i(?:32|64)\b', sig)
        if m is None or not scalar_launches:
            return None
        index = len(re.findall(r'%[\w.$]+\s*:', sig[:m.start()]))
        values = {call[index] if index < len(call) else None for call in scalar_launches}
        if len(values) != 1:
            return None
        value = next(iter(values))
        return value if type(value) is int and value > 0 else None

    xnumel, rnumel = scalar('xnumel'), scalar('r0_numel')
    if xnumel is None or rnumel is None:
        return None, 'missing or conflicting static launch dimensions'
    body = ttir[end:]
    if (re.findall(r'tt\.get_program_id\s+([xyz])\b', body) != ['x'] or
            'tt.get_num_programs' in body or
            not re.search(r'%xoffset\s*=\s*tt\.get_program_id\s+x\s*:', body)):
        return None, 'expected one program ID directly indexing one row'
    if not re.search(rf'%xmask\s*=\s*arith\.constant\s+{xnumel}\s*:', body):
        return None, 'row bound does not match wrapper xnumel'
    if not re.search(r'arith\.cmpi\s+slt,\s*%xoffset,\s*%xmask\s*:', body):
        return None, 'missing row predicate'
    m = re.search(r'%r0_index\s*=\s*tt\.make_range\s*\{end\s*=\s*(\d+)\s*:\s*i32,\s*start\s*=\s*0\s*:\s*i32\}', body)
    if not m:
        return None, 'missing static reduction range'
    rblock = int(m.group(1))
    if not (0 < rnumel <= rblock and rblock & (rblock - 1) == 0):
        return None, 'unsupported reduction block'
    if not re.search(rf'%r0_mask\s*=\s*arith\.constant\s+dense<{rnumel}>\s*:\s*tensor<1x{rblock}xi32>', body):
        return None, 'missing matching reduction bound'
    expanded = re.search(r'(%[\w.$]+)\s*=\s*tt\.expand_dims\s+%r0_index\s*\{axis\s*=\s*0\s*:\s*i32\}', body)
    if expanded is None or not re.search(r'arith\.cmpi\s+slt,\s*' + re.escape(expanded.group(1)) + r',\s*%r0_mask\s*:', body):
        return None, 'missing reduction lane predicate'
    if re.findall(r'"tt\.reduce".*axis\s*=\s*(\d+)\s*:', body) != ['1']:
        return None, 'expected a single axis-1 reduction'
    return xnumel, f'row-reduction: xnumel={xnumel}, XBLOCK=1, r0_numel={rnumel}, RBLOCK={rblock}'


def inject_grid(ttir: str, grid_x: int) -> tuple[str, str | None]:
    """Attach a static tts.grid function attribute to the TTIR function."""
    sig_data = get_sig_span(ttir)
    if sig_data is None:
        return ttir, 'TTIR signature missing'
    _, _, end = sig_data
    # The attributes block immediately follows the function signature.
    tail = ttir[end: end + 600]
    m = re.search(r'\battributes\s*\{(?P<attrs>[^{}]*)\}', tail)
    if m is None:
        return ttir, 'TTIR function attributes block not found'
    if 'tts.grid' in m.group('attrs'):
        return ttir, 'grid already annotated'
    insertion = end + m.end('attrs')
    extra = (', ' if m.group('attrs').strip() else '') + f'tts.grid = array<i64: {grid_x}, 1, 1>'
    return ttir[:insertion] + extra + ttir[insertion:], None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--wrapper', type=Path, required=True)
    ap.add_argument('--ttir-dir', type=Path, required=True)
    ap.add_argument('--out-dir', type=Path, required=True)
    ap.add_argument('--report', type=Path)
    ns = ap.parse_args()
    scan = read_wrapper(ns.wrapper)
    ns.out_dir.mkdir(parents=True, exist_ok=True)
    report = {'wrapper': str(ns.wrapper), 'kernel_launches': len(scan.launches), 'files': []}
    files = sorted(ns.ttir_dir.rglob('*.ttir'))
    annotated = 0
    for inp in files:
        content = inp.read_text()
        signature = get_sig_span(content)
        kernel = signature[0] if signature else inp.stem
        result = {'kernel': kernel, 'input': str(inp), 'status': 'skipped'}
        launches = scan.launches.get(kernel)
        if not launches:
            result['reason'] = 'kernel name not found in wrapper launches'
        else:
            output, args, reason = annotate(content, launches)
            if reason:
                result['reason'] = reason
            else:
                outpath = ns.out_dir / inp.relative_to(ns.ttir_dir)
                outpath.parent.mkdir(parents=True, exist_ok=True)
                scalar_launches = scan.launch_scalar_args.get(kernel, [])
                if kernel.startswith('triton_per_'):
                    grid, grid_reason = infer_row_reduction_grid(output, scalar_launches)
                else:
                    grid, grid_reason = infer_pointwise_grid(output, scalar_launches)
                if grid is not None:
                    new_output, grid_error = inject_grid(output, grid)
                    if grid_error is None:
                        output = new_output
                        result['grid'] = [grid, 1, 1]
                        result['grid_inference'] = grid_reason
                    else:
                        result['grid_note'] = grid_error
                else:
                    result['grid_note'] = grid_reason
                outpath.write_text(output)
                result.update(status='annotated', output=str(outpath), arguments=args, launches=len(launches))
                annotated += 1
        report['files'].append(result)
        print(f"{result['status']:9} {kernel}: {result.get('reason', str(len(result.get('arguments', []))) + ' pointer args')}\n", end='')
    path = ns.report or ns.out_dir / 'annotation_report.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(f'Annotated {annotated}/{len(files)} TTIR files. Report: {path}')


if __name__ == '__main__':
    main()
