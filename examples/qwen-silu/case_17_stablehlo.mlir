module {
  func.func public @triton_poi_fused__unsafe_view_mul_silu_6(%arg0: tensor<622592xf16> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 1, 128, 4864>, tts.logical_strides = array<i64: 622592, 4864, 1>, tts.parent_shape = array<i64: 622592>, tts.parent_strides = array<i64: 1>}, %arg1: tensor<622592xf16> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 128, 4864>, tts.logical_strides = array<i64: 4864, 1>, tts.parent_shape = array<i64: 622592>, tts.parent_strides = array<i64: 1>}, %arg2: i32 {tt.divisibility = 16 : i32}) -> tensor<622592xf16> attributes {noinline = false, tts.grid = array<i64: 1216, 1, 1>} {
    %cst = stablehlo.constant dense<1.000000e+00> : tensor<622592xf32>
    %0 = stablehlo.convert %arg0 : (tensor<622592xf16>) -> tensor<622592xf32>
    %1 = stablehlo.negate %0 : tensor<622592xf32>
    %2 = stablehlo.exponential %1 : tensor<622592xf32>
    %3 = stablehlo.add %2, %cst : tensor<622592xf32>
    %4 = stablehlo.divide %0, %3 : tensor<622592xf32>
    %5 = stablehlo.convert %arg1 : (tensor<622592xf16>) -> tensor<622592xf32>
    %6 = stablehlo.multiply %4, %5 : tensor<622592xf32>
    %7 = stablehlo.convert %6 : (tensor<622592xf32>) -> tensor<622592xf16>
    return %7 : tensor<622592xf16>
  }
}

