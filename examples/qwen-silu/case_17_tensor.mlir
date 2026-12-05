#map = affine_map<(d0) -> (d0)>
module {
  func.func public @triton_poi_fused__unsafe_view_mul_silu_6(%arg0: tensor<622592xf16> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 1, 128, 4864>, tts.logical_strides = array<i64: 622592, 4864, 1>, tts.parent_shape = array<i64: 622592>, tts.parent_strides = array<i64: 1>}, %arg1: tensor<622592xf16> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 128, 4864>, tts.logical_strides = array<i64: 4864, 1>, tts.parent_shape = array<i64: 622592>, tts.parent_strides = array<i64: 1>}, %arg2: i32 {tt.divisibility = 16 : i32}) -> tensor<622592xf16> attributes {noinline = false, tts.grid = array<i64: 1216, 1, 1>} {
    %cst = arith.constant 1.000000e+00 : f32
    %0 = tensor.empty() : tensor<622592xf32>
    %1 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel"]} ins(%arg0 : tensor<622592xf16>) outs(%0 : tensor<622592xf32>) {
    ^bb0(%in: f16, %out: f32):
      %11 = arith.extf %in : f16 to f32
      linalg.yield %11 : f32
    } -> tensor<622592xf32>
    %2 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel"]} ins(%1 : tensor<622592xf32>) outs(%0 : tensor<622592xf32>) {
    ^bb0(%in: f32, %out: f32):
      %11 = arith.negf %in : f32
      linalg.yield %11 : f32
    } -> tensor<622592xf32>
    %3 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel"]} ins(%2 : tensor<622592xf32>) outs(%0 : tensor<622592xf32>) {
    ^bb0(%in: f32, %out: f32):
      %11 = math.exp %in : f32
      linalg.yield %11 : f32
    } -> tensor<622592xf32>
    %4 = linalg.fill ins(%cst : f32) outs(%0 : tensor<622592xf32>) -> tensor<622592xf32>
    %5 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%3, %4 : tensor<622592xf32>, tensor<622592xf32>) outs(%0 : tensor<622592xf32>) {
    ^bb0(%in: f32, %in_0: f32, %out: f32):
      %11 = arith.addf %in, %in_0 : f32
      linalg.yield %11 : f32
    } -> tensor<622592xf32>
    %6 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%1, %5 : tensor<622592xf32>, tensor<622592xf32>) outs(%0 : tensor<622592xf32>) {
    ^bb0(%in: f32, %in_0: f32, %out: f32):
      %11 = arith.divf %in, %in_0 : f32
      linalg.yield %11 : f32
    } -> tensor<622592xf32>
    %7 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel"]} ins(%arg1 : tensor<622592xf16>) outs(%0 : tensor<622592xf32>) {
    ^bb0(%in: f16, %out: f32):
      %11 = arith.extf %in : f16 to f32
      linalg.yield %11 : f32
    } -> tensor<622592xf32>
    %8 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%6, %7 : tensor<622592xf32>, tensor<622592xf32>) outs(%0 : tensor<622592xf32>) {
    ^bb0(%in: f32, %in_0: f32, %out: f32):
      %11 = arith.mulf %in, %in_0 : f32
      linalg.yield %11 : f32
    } -> tensor<622592xf32>
    %9 = tensor.empty() : tensor<622592xf16>
    %10 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel"]} ins(%8 : tensor<622592xf32>) outs(%9 : tensor<622592xf16>) {
    ^bb0(%in: f32, %out: f16):
      %11 = arith.truncf %in : f32 to f16
      linalg.yield %11 : f16
    } -> tensor<622592xf16>
    return %10 : tensor<622592xf16>
  }
}

