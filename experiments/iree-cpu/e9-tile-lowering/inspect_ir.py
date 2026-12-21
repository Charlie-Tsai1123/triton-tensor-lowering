from collections import Counter
from pathlib import Path

from iree.compiler import ir


def walk(op):
    yield op

    for region in op.regions:
        for block in region.blocks:
            for child in block.operations:
                yield from walk(child.operation)


with ir.Context() as ctx:
    ctx.allow_unregistered_dialects = True

    module = ir.Module.parse(
        Path("scaled_i8_generic.mlir").read_text()
    )

    operations = list(walk(module.operation))

    print("=== Operation counts ===")

    for name, count in sorted(
        Counter(op.name for op in operations).items()
    ):
        print(f"{name:35s} {count}")

    print("\n=== Memory operations ===")

    for op in operations:
        if op.name not in {
            "tts.make_tptr",
            "tts.load",
            "tts.store",
        }:
            continue

        print("\nOperation:", op.name)

        print("Operand types:")
        for operand in op.operands:
            print("  ", operand.type)

        print("Result types:")
        for result in op.results:
            print("  ", result.type)

        print("Attributes:", op.attributes)
