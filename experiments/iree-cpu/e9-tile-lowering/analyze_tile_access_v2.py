#!/usr/bin/env python3
"""Static finite-domain access analysis for the E9 tile-preserving prototype.
Does not execute tensor arithmetic. Rejects unsupported memory geometry.
Run using the same IREE Python environment as inspect_ir.py.
"""
import argparse
import itertools
import json
import math
import re
from pathlib import Path

import numpy as np
from iree.compiler import ir

DYNAMIC = -(1 << 63)
TENSOR = object()


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


# Unknown dialect operation properties are not consistently exposed by
# Operation.attributes. Read only the property dictionaries of tt/tts ops
# from the generic printer output and associate them with the parsed SSA tree.
# This is an exchange-format workaround, not a kernel-specific matcher.
PROPERTIES = {}
ATTR_CACHE = {}


def attribute_items(mapping):
    for item in mapping:
        if isinstance(item, str):
            yield item, mapping[item]
        else:
            yield str(item.name), item.attr


def normalized(name):
    return name.replace('_', '').lower()


def property_records(text):
    # triton-shared-opt --mlir-print-op-generic prints each operation's
    # header on a single line. Reject unexpected headers via the op-order check.
    pattern = re.compile(r'^\s*(?:%[^=]+?=\s*)?"((?:tt|tts)\.[^"\s]+)"\([^)]*\)\s*')
    for line in text.splitlines():
        m = pattern.match(line)
        if not m:
            continue
        suffix = line[m.end():]
        if not suffix.startswith('<{'):
            yield m.group(1), None
            continue
        depth, quoted, escaped = 0, False, False
        for j, ch in enumerate(suffix[1:], start=1):
            if quoted:
                if escaped:
                    escaped = False
                elif ch == chr(92):
                    escaped = True
                elif ch == '"':
                    quoted = False
            elif ch == '"':
                quoted = True
            elif ch == '{':
                depth += 1
            elif ch == '}':
                depth -= 1
                if depth == 0:
                    require(suffix[j+1:j+2] == '>', 'invalid generic property delimiter')
                    yield m.group(1), suffix[1:j+1]
                    break
        else:
            raise ValueError(f'property dictionary not on one line: {m.group(1)}')


def bind_properties(module, text):
    PROPERTIES.clear()
    ATTR_CACHE.clear()
    ops = [o for o in walk(module.operation) if o.name.startswith(('tt.', 'tts.'))]
    records = list(property_records(text))
    require([o.name for o in ops] == [name for name, _ in records],
            'generic property headers do not match parsed operation order')
    for op, (_, raw) in zip(ops, records):
        if raw is not None:
            PROPERTIES[op] = dict(attribute_items(ir.DictAttr(ir.Attribute.parse(raw))))
    print(f'Generic properties: {len(PROPERTIES)} / {len(ops)} Triton/TTS ops')


def attrs(op):
    if op not in ATTR_CACHE:
        result = {normalized(k): v for k, v in PROPERTIES.get(op, {}).items()}
        for name, value in attribute_items(op.attributes):
            key = normalized(name)
            if key in result:
                require(result[key] == value, f'conflicting property/attribute: {op.name}.{name}')
            result[key] = value
        ATTR_CACHE[op] = result
    return ATTR_CACHE[op]


def attr(op, *names, default=None):
    a = attrs(op)
    for n in names:
        key = n.replace('_', '').lower()
        if key in a:
            return a[key]
    return default


def array(a):
    require(a is not None, 'missing array attribute')
    for cls in (ir.DenseI64ArrayAttr, ir.DenseI32ArrayAttr, ir.ArrayAttr):
        try:
            return [int(x) if isinstance(x, int) else int(ir.IntegerAttr(x).value)
                    for x in cls(a)]
        except (ValueError, TypeError):
            pass
    raise ValueError(f'unsupported array attribute: {a}')


def mixed(static, dynamic):
    it = iter(dynamic)
    result = [next(it) if x == DYNAMIC else x for x in static]
    require(next(it, None) is None, 'unused dynamic operands')
    return result


def row_strides(shape):
    return [math.prod(shape[i + 1:]) for i in range(len(shape))]


def trunc_div(a, b):
    require(b != 0, 'division by zero')
    return (abs(a) // abs(b)) * (-1 if (a < 0) != (b < 0) else 1)


def integer_width(t):
    s = str(t)
    return 64 if s == 'index' else int(s[1:]) if s.startswith('i') and s[1:].isdigit() else None


def checked(v, t):
    w = integer_width(t)
    require(w is not None, f'unsupported scalar type {t}')
    if w == 1:
        require(v in (0, 1), 'invalid boolean')
    else:
        require(-(1 << (w-1)) <= v < (1 << (w-1)), f'signed overflow: {v} in {t}')
    return v


def walk(op):
    yield op
    for r in op.regions:
        for b in r.blocks:
            for child in b.operations:
                yield from walk(child.operation)


def one_block(op, r=0):
    blocks = list(op.regions[r].blocks)
    require(len(blocks) == 1, f'expected one block in {op.name}')
    return blocks[0]


def analyze(module, nonnull_args):
    funcs = [o for o in walk(module.operation) if o.name == 'tt.func']
    require(len(funcs) == 1, 'expected one tt.func')
    f = funcs[0]
    block = one_block(f)
    grid = array(attr(f, 'tts.grid'))
    require(len(grid) == 3 and all(x > 0 for x in grid), 'static positive 3D grid required')
    require(math.prod(grid) <= 4096, 'grid exceeds prototype analysis budget')
    require(attr(f, 'tts.assume_disjoint_args') is not None, 'requires trusted disjoint-args contract')
    raw_arg_attrs = attr(f, 'arg_attrs')
    require(raw_arg_attrs is not None, f'missing tt.func arg_attrs; available: {sorted(attrs(f))}')
    arg_attrs = list(ir.ArrayAttr(raw_arg_attrs))
    require(len(arg_attrs) == len(block.arguments), 'arg_attrs count mismatch')
    shapes = {}
    args = list(block.arguments)
    arg_ids = {v: i for i, v in enumerate(args)}
    for i, (v, a) in enumerate(zip(args, arg_attrs)):
        if not str(v.type).startswith('!tt.ptr<'):
            continue
        d = dict(attribute_items(ir.DictAttr(a)))
        shape = array(d.get('tts.logical_shape'))
        parent = array(d.get('tts.parent_shape'))
        strides = array(d.get('tts.parent_strides'))
        require(len(shape) in (1, 2) and all(x > 0 for x in shape), f'unsupported logical shape arg{i}')
        require(parent == [math.prod(shape)] and strides == [1], f'non-contiguous parent arg{i}')
        shapes[i] = shape
    require(set(nonnull_args) <= set(shapes), 'nonnull argument not a pointer')
    ops = list(walk(f))
    ids = {o: i for i, o in enumerate(ops)}
    records = {}
    coverage = {}
    reads, writes = set(), set()
    steps = 0
    # Scalar address SSA uses are interpreted exactly for this bounded domain.
    # All tensor values are opaque; they cannot control memory geometry.
    def run_block(b, env, pid):
        nonlocal steps
        for view in b.operations:
            o = view.operation
            name = o.name
            steps += 1
            require(steps <= 3_000_000, 'analysis step budget exceeded')
            if name in ('scf.yield', 'tt.return'):
                return [env[v] for v in o.operands]
            v = [env[x] for x in o.operands]
            result = None
            if name == 'arith.constant':
                result = [int(ir.IntegerAttr(attr(o, 'value')).value)] if integer_width(o.results[0].type) else [TENSOR]
            elif name == 'tt.get_program_id':
                a = attr(o, 'axis')
                require(a is not None, 'missing program-id axis')
                # Generic Triton axis is an integer enum (0=x,1=y,2=z).
                try:
                    axis = int(ir.IntegerAttr(a).value)
                except (ValueError, TypeError):
                    s = str(a).strip('"')
                    m = re.fullmatch(r'#tt\.[\w.]+<\s*([xyz])\s*>', s)
                    if m:
                        s = m.group(1)
                    axis = {'x': 0, 'y': 1, 'z': 2}.get(s, -1)
                require(0 <= axis < 3, f'unsupported program-id axis {a}')
                result = [pid[axis]]
            elif name == 'tt.ptr_to_int':
                i = arg_ids.get(o.operands[0])
                require(i in nonnull_args, f'arg{i} requires explicit nonnull specialization')
                # Abstract nonzero token, only usable by the checked cmpi case.
                result = [('nonnull', i)]
            elif name == 'arith.cmpi':
                pred = int(ir.IntegerAttr(attr(o, 'predicate')).value)
                require(pred in (0, 1), 'only eq/ne comparisons supported')
                if isinstance(v[0], tuple) or isinstance(v[1], tuple):
                    require((isinstance(v[0], tuple) and v[0][0] == 'nonnull' and v[1] == 0) or
                            (isinstance(v[1], tuple) and v[1][0] == 'nonnull' and v[0] == 0), 'pointer integer escape')
                else:
                    require(all(type(x) is int for x in v), 'non-scalar comparison')
                result = [int((v[0] == v[1]) if pred == 0 else (v[0] != v[1]))]
            elif name in ('arith.addi', 'arith.subi', 'arith.muli', 'arith.divsi', 'arith.remsi', 'arith.minsi', 'arith.maxsi', 'arith.index_cast', 'arith.extsi'):
                require(all(type(x) is int for x in v), f'non-scalar address arithmetic: {name}')
                a = v[0]
                if name in ('arith.index_cast', 'arith.extsi'):
                    n = a
                else:
                    z = v[1]
                    if name == 'arith.addi': n = a + z
                    elif name == 'arith.subi': n = a - z
                    elif name == 'arith.muli': n = a * z
                    elif name == 'arith.divsi': n = trunc_div(a, z)
                    elif name == 'arith.remsi': n = a - trunc_div(a, z) * z
                    elif name == 'arith.minsi': n = min(a, z)
                    else: n = max(a, z)
                result = [checked(n, o.results[0].type)]
            elif name == 'scf.for':
                lo, hi, st, *carried = v
                require(all(type(x) is int for x in (lo, hi, st)) and st > 0, 'nonstatic/invalid loop bounds')
                require(len(range(lo, hi, st)) <= 4096, 'loop exceeds analysis budget')
                inner = one_block(o)
                for k in range(lo, hi, st):
                    child_env = dict(env)
                    child_env.update(zip(inner.arguments, [k, *carried]))
                    carried = run_block(inner, child_env, pid)
                result = carried
            elif name == 'scf.if':
                require(type(v[0]) is int and v[0] in (0, 1), 'non-scalar condition')
                result = run_block(one_block(o, 0 if v[0] else 1), dict(env), pid)
            elif name == 'tts.make_tptr':
                i = arg_ids.get(o.operands[0])
                require(i in shapes, 'pointer base must be a tensor argument')
                size_a = array(attr(o, 'static_sizes', 'staticSizes'))
                stride_a = array(attr(o, 'static_strides', 'staticStrides'))
                off_a = array(attr(o, 'static_offsets', 'staticOffsets'))
                order = array(attr(o, 'order'))
                shape_a = array(attr(o, 'shape', 'static_shape', 'static_shapes'))
                require(not order and all(x == 0 for x in shape_a), 'unsupported TTS order/shape')
                # TTS operand groups: base, sizes, strides, offsets.
                groups = [size_a, stride_a, off_a]
                nd = [g.count(DYNAMIC) for g in groups]
                require(len(v) == 1 + sum(nd), 'make_tptr operand segment mismatch')
                segments = attr(o, 'operandSegmentSizes')
                if segments is not None:
                    require(array(segments) == [1, *nd], f'unexpected make_tptr operand segments: {segments}')
                require(all(type(x) is int for x in v[1:]), 'non-scalar pointer geometry')
                pos = 1
                vals = []
                for g, count in zip(groups, nd):
                    vals.append(mixed(g, v[pos:pos + count]))
                    pos += count
                sizes, strides, offsets = vals
                require(len(sizes) == len(strides) == len(offsets) == len(shapes[i]), 'rank mismatch')
                require(strides == row_strides(shapes[i]), f'non-row-major access arg{i}: {strides}')
                require(all(s > 0 for s in sizes), 'invalid sizes')
                # A TTS pointer contributes sum(offsets) in linear element units.
                linear = sum(offsets)
                require(linear >= 0, 'negative linear offset')
                coords = [(linear // stride) % extent for stride, extent in zip(strides, shapes[i])]
                require(linear < math.prod(shapes[i]), 'linear offset out of bounds')
                result = [('ptr', i, tuple(sizes), tuple(coords))]
            elif name in ('tts.load', 'tts.store'):
                p = v[0]
                require(isinstance(p, tuple) and p[0] == 'ptr', 'unknown structured pointer')
                _, i, sizes, coords = p
                is_store = name == 'tts.store'
                base = 2 if is_store else 1
                masks = array(attr(o, 'static_mask_dims'))
                require(len(v) - base == masks.count(DYNAMIC), 'unsupported other/mask operands')
                mask = mixed(masks, v[base:])
                require(tuple(mask) == sizes, f'partial mask: arg{i}, pid={pid}, mask={mask}, tile={sizes}')
                require(all(0 <= c and c+s <= d for c,s,d in zip(coords,sizes,shapes[i])), f'out-of-bounds slice arg{i}: {coords} {sizes}')
                tensor_type = o.operands[1].type if is_store else o.results[0].type
                require(tuple(ir.RankedTensorType(tensor_type).shape) == sizes, 'memory op tensor shape mismatch')
                key = ids[o]
                if key not in records:
                    records[key] = {'op': name, 'argument': i, 'shape': shapes[i], 'tile': list(sizes), 'min_offsets': list(coords), 'max_offsets': list(coords), 'instances': 0}
                rec = records[key]
                require(rec['argument'] == i and rec['tile'] == list(sizes), 'varying base or tile sizes')
                rec['min_offsets'] = [min(a,b) for a,b in zip(rec['min_offsets'],coords)]
                rec['max_offsets'] = [max(a,b) for a,b in zip(rec['max_offsets'],coords)]
                rec['instances'] += 1
                if is_store:
                    writes.add(i)
                    if i not in coverage:
                        require(math.prod(shapes[i]) <= 16_777_216, 'output coverage budget exceeded')
                        coverage[i] = np.zeros(shapes[i], dtype=np.bool_)
                    sl = tuple(slice(c,c+s) for c,s in zip(coords,sizes))
                    require(not coverage[i][sl].any(), f'overlapping output writes arg{i}: {coords}')
                    coverage[i][sl] = True
                    result = []
                else:
                    reads.add(i)
                    result = [TENSOR]
            elif name in ('tensor.empty', 'tensor.expand_shape', 'linalg.fill', 'linalg.generic', 'linalg.matmul', 'linalg.transpose'):
                # The actual computation is preserved, not interpreted or rewritten.
                # Verify no hidden pointer or external memory ops in nested regions.
                for nested in walk(o):
                    if nested is o or nested == o:
                        continue
                    require(nested.name.startswith('arith.') or nested.name in ('linalg.index', 'linalg.yield'), f'unsupported nested op {nested.name}')
                require(all(str(r.type).startswith('tensor<') and '!tt.ptr' not in str(r.type) for r in o.results), f'non-tensor result: {name}')
                require(not any(str(x.type).startswith('!tt.ptr') or '!tt.ptr' in str(x.type) for x in o.operands), f'pointer escapes into {name}')
                result = [TENSOR] * len(o.results)
            else:
                raise ValueError(f'unsupported op: {name}')
            require(len(result) == len(o.results), f'result count mismatch: {name}')
            env.update(zip(o.results, result))
        raise ValueError('block missing terminator')

    for pid in itertools.product(*(range(x) for x in grid)):
        # Unused scalar ABI args remain intentionally unbound/opaque; any address use fails.
        env = {v: ('base', i) if i in shapes else TENSOR for i,v in enumerate(args)}
        run_block(block, env, pid)
    require(writes and not reads.intersection(writes), 'requires disjoint read-only inputs and write-only outputs')
    for i, cov in coverage.items():
        require(cov.all(), f'incomplete output arg{i}: {int(cov.sum())}/{cov.size}')
    return {'grid': grid, 'nonnull_args': sorted(nonnull_args), 'reads': sorted(reads), 'writes': sorted(writes), 'output_coverage': {str(i): int(c.sum()) for i,c in coverage.items()}, 'accesses': [dict(id=k, **v) for k,v in sorted(records.items())], 'interpreted_operations': steps}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('input')
    p.add_argument('--nonnull-arg', action='append', type=int, default=[])
    p.add_argument('--output', default='access_report.json')
    a = p.parse_args()
    with ir.Context() as ctx:
        ctx.allow_unregistered_dialects = True
        text = Path(a.input).read_text()
        m = ir.Module.parse(text)
        bind_properties(m, text)
        try:
            report = analyze(m, set(a.nonnull_arg))
        finally:
            ATTR_CACHE.clear()
            PROPERTIES.clear()
    Path(a.output).write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))
    print('PASS: full-mask, in-bounds slices and unique complete output coverage under the stated contracts.')


if __name__ == '__main__':
    main()
