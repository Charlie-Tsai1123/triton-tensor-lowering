module {
  func.func public @triton_per_fused__to_copy__unsafe_view_add_mean_mul_pow_rsqrt_10(%arg0: tensor<114688xf16> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 1, 128, 896>, tts.logical_strides = array<i64: 114688, 896, 1>, tts.parent_shape = array<i64: 114688>, tts.parent_strides = array<i64: 1>}, %arg1: tensor<114688xf16> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 128, 896>, tts.logical_strides = array<i64: 896, 1>, tts.parent_shape = array<i64: 114688>, tts.parent_strides = array<i64: 1>}, %arg2: tensor<114688xf16> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 128, 896>, tts.logical_strides = array<i64: 896, 1>, tts.parent_shape = array<i64: 114688>, tts.parent_strides = array<i64: 1>}, %arg3: tensor<896xf16> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 896>, tts.logical_strides = array<i64: 1>, tts.parent_shape = array<i64: 896>, tts.parent_strides = array<i64: 1>}, %arg4: tensor<114688xf16> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 1, 128, 896>, tts.logical_strides = array<i64: 114688, 896, 1>, tts.parent_shape = array<i64: 114688>, tts.parent_strides = array<i64: 1>}, %arg5: i32 {tt.divisibility = 16 : i32}, %arg6: i32 {tt.divisibility = 16 : i32}) -> tensor<114688xf16> attributes {noinline = false, tts.grid = array<i64: 128, 1, 1>} {
    %cst = stablehlo.constant dense<9.99999997E-7> : tensor<128x1xf32>
    %cst_0 = stablehlo.constant dense<8.960000e+02> : tensor<128x1xf32>
    %cst_1 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %0 = stablehlo.broadcast_in_dim %arg3, dims = [1] : (tensor<896xf16>) -> tensor<128x896xf16>
    %1 = stablehlo.convert %0 : (tensor<128x896xf16>) -> tensor<128x896xf32>
    %2 = stablehlo.reshape %arg0 : (tensor<114688xf16>) -> tensor<128x896xf16>
    %3 = stablehlo.convert %2 : (tensor<128x896xf16>) -> tensor<128x896xf32>
    %4 = stablehlo.reshape %arg1 : (tensor<114688xf16>) -> tensor<128x896xf16>
    %5 = stablehlo.convert %4 : (tensor<128x896xf16>) -> tensor<128x896xf32>
    %6 = stablehlo.add %3, %5 : tensor<128x896xf32>
    %7 = stablehlo.reshape %arg2 : (tensor<114688xf16>) -> tensor<128x896xf16>
    %8 = stablehlo.convert %7 : (tensor<128x896xf16>) -> tensor<128x896xf32>
    %9 = stablehlo.add %6, %8 : tensor<128x896xf32>
    %10 = stablehlo.multiply %9, %9 : tensor<128x896xf32>
    %11 = stablehlo.reduce(%10 init: %cst_1) applies stablehlo.add across dimensions = [1] : (tensor<128x896xf32>, tensor<f32>) -> tensor<128xf32>
    %12 = stablehlo.reshape %11 : (tensor<128xf32>) -> tensor<128x1xf32>
    %13 = stablehlo.divide %12, %cst_0 : tensor<128x1xf32>
    %14 = stablehlo.add %13, %cst : tensor<128x1xf32>
    %15 = stablehlo.rsqrt %14 : tensor<128x1xf32>
    %16 = stablehlo.reshape %15 : (tensor<128x1xf32>) -> tensor<128xf32>
    %17 = stablehlo.broadcast_in_dim %16, dims = [0] : (tensor<128xf32>) -> tensor<128x896xf32>
    %18 = stablehlo.multiply %9, %17 : tensor<128x896xf32>
    %19 = stablehlo.multiply %1, %18 : tensor<128x896xf32>
    %20 = stablehlo.convert %19 : (tensor<128x896xf32>) -> tensor<128x896xf16>
    %21 = stablehlo.reshape %20 : (tensor<128x896xf16>) -> tensor<114688xf16>
    return %21 : tensor<114688xf16>
  }
}
