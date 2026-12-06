module {
  func.func public @triton_per_fused__to_copy__unsafe_view_add_mean_mul_pow_rsqrt_12(%arg0: tensor<114688xf16> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 1, 128, 896>, tts.logical_strides = array<i64: 114688, 896, 1>, tts.parent_shape = array<i64: 114688>, tts.parent_strides = array<i64: 1>}, %arg1: tensor<114688xf16> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 128, 896>, tts.logical_strides = array<i64: 896, 1>, tts.parent_shape = array<i64: 114688>, tts.parent_strides = array<i64: 1>}, %arg2: tensor<114688xf16> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 128, 896>, tts.logical_strides = array<i64: 896, 1>, tts.parent_shape = array<i64: 114688>, tts.parent_strides = array<i64: 1>}, %arg3: tensor<114688xf16> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 128, 896>, tts.logical_strides = array<i64: 896, 1>, tts.parent_shape = array<i64: 114688>, tts.parent_strides = array<i64: 1>}, %arg4: tensor<114688xf16> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 128, 896>, tts.logical_strides = array<i64: 896, 1>, tts.parent_shape = array<i64: 114688>, tts.parent_strides = array<i64: 1>}, %arg5: tensor<896xf16> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 896>, tts.logical_strides = array<i64: 1>, tts.parent_shape = array<i64: 896>, tts.parent_strides = array<i64: 1>}, %arg6: tensor<114688xf16> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 1, 128, 896>, tts.logical_strides = array<i64: 114688, 896, 1>, tts.parent_shape = array<i64: 114688>, tts.parent_strides = array<i64: 1>}, %arg7: i32 {tt.divisibility = 16 : i32}, %arg8: i32 {tt.divisibility = 16 : i32}) -> (tensor<114688xf16>, tensor<114688xf16>) attributes {noinline = false, tts.assume_disjoint_args, tts.grid = array<i64: 128, 1, 1>, tts.output_args = array<i64: 0, 6>} {
    %cst = stablehlo.constant dense<9.99999997E-7> : tensor<128x1xf32>
    %cst_0 = stablehlo.constant dense<8.960000e+02> : tensor<128x1xf32>
    %cst_1 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %0 = stablehlo.reshape %arg0 : (tensor<114688xf16>) -> tensor<128x896xf16>
    %1 = stablehlo.convert %0 : (tensor<128x896xf16>) -> tensor<128x896xf32>
    %2 = stablehlo.reshape %arg1 : (tensor<114688xf16>) -> tensor<128x896xf16>
    %3 = stablehlo.convert %2 : (tensor<128x896xf16>) -> tensor<128x896xf32>
    %4 = stablehlo.add %1, %3 : tensor<128x896xf32>
    %5 = stablehlo.reshape %arg2 : (tensor<114688xf16>) -> tensor<128x896xf16>
    %6 = stablehlo.convert %5 : (tensor<128x896xf16>) -> tensor<128x896xf32>
    %7 = stablehlo.add %4, %6 : tensor<128x896xf32>
    %8 = stablehlo.reshape %arg3 : (tensor<114688xf16>) -> tensor<128x896xf16>
    %9 = stablehlo.convert %8 : (tensor<128x896xf16>) -> tensor<128x896xf32>
    %10 = stablehlo.add %7, %9 : tensor<128x896xf32>
    %11 = stablehlo.reshape %arg4 : (tensor<114688xf16>) -> tensor<128x896xf16>
    %12 = stablehlo.convert %11 : (tensor<128x896xf16>) -> tensor<128x896xf32>
    %13 = stablehlo.add %10, %12 : tensor<128x896xf32>
    %14 = stablehlo.convert %13 : (tensor<128x896xf32>) -> tensor<128x896xf16>
    %15 = stablehlo.broadcast_in_dim %arg5, dims = [1] : (tensor<896xf16>) -> tensor<128x896xf16>
    %16 = stablehlo.convert %15 : (tensor<128x896xf16>) -> tensor<128x896xf32>
    %17 = stablehlo.multiply %13, %13 : tensor<128x896xf32>
    %18 = stablehlo.reduce(%17 init: %cst_1) applies stablehlo.add across dimensions = [1] : (tensor<128x896xf32>, tensor<f32>) -> tensor<128xf32>
    %19 = stablehlo.reshape %18 : (tensor<128xf32>) -> tensor<128x1xf32>
    %20 = stablehlo.divide %19, %cst_0 : tensor<128x1xf32>
    %21 = stablehlo.add %20, %cst : tensor<128x1xf32>
    %22 = stablehlo.rsqrt %21 : tensor<128x1xf32>
    %23 = stablehlo.reshape %22 : (tensor<128x1xf32>) -> tensor<128xf32>
    %24 = stablehlo.broadcast_in_dim %23, dims = [0] : (tensor<128xf32>) -> tensor<128x896xf32>
    %25 = stablehlo.multiply %13, %24 : tensor<128x896xf32>
    %26 = stablehlo.multiply %16, %25 : tensor<128x896xf32>
    %27 = stablehlo.convert %26 : (tensor<128x896xf32>) -> tensor<128x896xf16>
    %28 = stablehlo.reshape %14 : (tensor<128x896xf16>) -> tensor<114688xf16>
    %29 = stablehlo.reshape %27 : (tensor<128x896xf16>) -> tensor<114688xf16>
    return %28, %29 : tensor<114688xf16>, tensor<114688xf16>
  }
}
