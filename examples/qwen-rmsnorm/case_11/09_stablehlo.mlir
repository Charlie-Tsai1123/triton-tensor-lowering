module {
  func.func public @triton_per_fused__to_copy__unsafe_view_add_mean_mul_pow_rsqrt_9(%arg0: tensor<114688xf16> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 1, 128, 896>, tts.logical_strides = array<i64: 114688, 896, 1>, tts.parent_shape = array<i64: 114688>, tts.parent_strides = array<i64: 1>}, %arg1: tensor<114688xf16> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 128, 896>, tts.logical_strides = array<i64: 896, 1>, tts.parent_shape = array<i64: 114688>, tts.parent_strides = array<i64: 1>}, %arg2: tensor<896xf16> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 896>, tts.logical_strides = array<i64: 1>, tts.parent_shape = array<i64: 896>, tts.parent_strides = array<i64: 1>}, %arg3: tensor<114688xf16> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 1, 128, 896>, tts.logical_strides = array<i64: 114688, 896, 1>, tts.parent_shape = array<i64: 114688>, tts.parent_strides = array<i64: 1>}, %arg4: i32 {tt.divisibility = 16 : i32}, %arg5: i32 {tt.divisibility = 16 : i32}) -> tensor<114688xf16> attributes {noinline = false, tts.grid = array<i64: 128, 1, 1>} {
    %cst = stablehlo.constant dense<9.99999997E-7> : tensor<128x1xf32>
    %cst_0 = stablehlo.constant dense<8.960000e+02> : tensor<128x1xf32>
    %cst_1 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %0 = stablehlo.broadcast_in_dim %arg2, dims = [1] : (tensor<896xf16>) -> tensor<128x896xf16>
    %1 = stablehlo.convert %0 : (tensor<128x896xf16>) -> tensor<128x896xf32>
    %2 = stablehlo.reshape %arg0 : (tensor<114688xf16>) -> tensor<128x896xf16>
    %3 = stablehlo.convert %2 : (tensor<128x896xf16>) -> tensor<128x896xf32>
    %4 = stablehlo.reshape %arg1 : (tensor<114688xf16>) -> tensor<128x896xf16>
    %5 = stablehlo.convert %4 : (tensor<128x896xf16>) -> tensor<128x896xf32>
    %6 = stablehlo.add %3, %5 : tensor<128x896xf32>
    %7 = stablehlo.multiply %6, %6 : tensor<128x896xf32>
    %8 = stablehlo.reduce(%7 init: %cst_1) applies stablehlo.add across dimensions = [1] : (tensor<128x896xf32>, tensor<f32>) -> tensor<128xf32>
    %9 = stablehlo.reshape %8 : (tensor<128xf32>) -> tensor<128x1xf32>
    %10 = stablehlo.divide %9, %cst_0 : tensor<128x1xf32>
    %11 = stablehlo.add %10, %cst : tensor<128x1xf32>
    %12 = stablehlo.rsqrt %11 : tensor<128x1xf32>
    %13 = stablehlo.reshape %12 : (tensor<128x1xf32>) -> tensor<128xf32>
    %14 = stablehlo.broadcast_in_dim %13, dims = [0] : (tensor<128xf32>) -> tensor<128x896xf32>
    %15 = stablehlo.multiply %6, %14 : tensor<128x896xf32>
    %16 = stablehlo.multiply %1, %15 : tensor<128x896xf32>
    %17 = stablehlo.convert %16 : (tensor<128x896xf32>) -> tensor<128x896xf16>
    %18 = stablehlo.reshape %17 : (tensor<128x896xf16>) -> tensor<114688xf16>
    return %18 : tensor<114688xf16>
  }
}
