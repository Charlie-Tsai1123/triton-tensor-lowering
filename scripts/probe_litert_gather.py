from pathlib import Path
from qwen_rmsnorm_litert import direct_export

root = Path("results/litert_gather_probe")
root.mkdir(parents=True, exist_ok=True)

results = {}

for dtype in ["f16", "f32"]:
    for index in ["i64", "i32"]:

        name = f"{dtype}_{index}"
        dst = root / name
        dst.mkdir(parents=True, exist_ok=True)

        model = dst / "model.tflite"
        model.unlink(missing_ok=True)

        text = f"""
module {{
  func.func public @main(
      %table: tensor<32x8x{dtype}>,
      %indices: tensor<4x1x{index}>
  ) -> tensor<4x8x{dtype}> {{

    %0 = "stablehlo.gather"(%table, %indices) <{{
      dimension_numbers = #stablehlo.gather<
        offset_dims = [1],
        collapsed_slice_dims = [0],
        start_index_map = [0],
        index_vector_dim = 1>,
      indices_are_sorted = false,
      slice_sizes = array<i64: 1, 8>
    }}> : (
      tensor<32x8x{dtype}>,
      tensor<4x1x{index}>
    ) -> tensor<4x8x{dtype}>

    return %0 : tensor<4x8x{dtype}>
  }}
}}
"""

        (dst / "input.mlir").write_text(text)

        print(f"\n=== Testing {name} ===", flush=True)

        try:
            data = direct_export(text, dst)

            assert data[4:8] == b"TFL3"

            model.write_bytes(data)

            results[name] = "PASS"

            print(f"PASS: {len(data)} bytes")

        except Exception as exc:
            results[name] = "FAIL"

            (dst / "error.log").write_text(str(exc))

            print(f"FAIL: {exc}")

print("\n===== Gather Legalization Summary =====")

for name, status in results.items():
    print(f"{name:12s} {status}")
