#!/usr/bin/env python3

from pathlib import Path
import re
import numpy as np

AUDIT = Path(
    "results/qwen_metadata/upstream_first_gather_v5"
)

MAPS = Path(
    "results/qwen_metadata/gather_index_maps_v6"
)


def numbers(text):
    return tuple(int(x) for x in re.findall(r"\d+", text))


for case in (1, 4, 7, 18):

    paths = list(AUDIT.glob(
        f"{case:02d}_*/08_whole_grid_tensor.mlir"
    ))
    assert len(paths) == 1, f"Missing V6 IR: {case:02d}"

    ir = paths[0].read_text()

    # No tiled Gather or GPU grid should remain.
    for op in (
        "scf.forall",
        "tensor.gather",
        "tensor.parallel_insert_slice",
    ):
        assert op not in ir, (case, op)

    # Read the actual reshape dimensions and input type.
    expanded = re.search(
        r"tensor\.expand_shape[^\n]*"
        r"output_shape\s*\[([^\]]+)\]"
        r"[^\n]*:\s*tensor<(\d+)xf16>",
        ir,
    )
    assert expanded, f"Missing expand_shape: {case:02d}"

    source_shape = numbers(expanded.group(1))
    input_size = int(expanded.group(2))

    # Read the actual transpose permutation.
    transposed = re.search(
        r"linalg\.transpose[^\n]*"
        r"permutation\s*=\s*\[([^\]]+)\]",
        ir,
    )
    assert transposed, f"Missing transpose: {case:02d}"

    permutation = numbers(transposed.group(1))

    # Execute the high-level tensor operations.
    parent = np.arange(input_size, dtype=np.int64)

    result = parent.reshape(source_shape)
    result = result.transpose(permutation)

    # If the compiler emitted broadcast, apply it.
    broadcasted = re.search(
        r"linalg\.broadcast[^\n]*"
        r"outs\([^\n]*:\s*tensor<([0-9x]+)xf16>\)"
        r"\s*dimensions\s*=\s*\[([^\]]+)\]",
        ir,
    )

    if broadcasted:
        dest_shape = tuple(
            int(v) for v in broadcasted.group(1).split("x")
        )
        dimensions = numbers(broadcasted.group(2))

        for dim in sorted(dimensions):
            result = np.expand_dims(result, axis=dim)

        result = np.broadcast_to(result, dest_shape)

    actual = result.reshape(-1)

    # Reference: indices recovered from original V5 IR.
    indices = np.load(
        MAPS / f"case_{case:02d}_indices.npy"
    )

    expected = parent[indices]

    np.testing.assert_array_equal(actual, expected)

    print(
        f"PASS Case {case:02d}: "
        f"{actual.size} elements, "
        f"source_shape={source_shape}, "
        f"permutation={permutation}, "
        f"broadcast={broadcasted is not None}"
    )

print("All four V6 high-level mappings match V5 Gather indices.")
