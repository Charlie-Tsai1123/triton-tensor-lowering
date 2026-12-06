module {
  func.func public @triton_per_fused__to_copy__unsafe_view_add_embedding_mean_mul_pow_rsqrt_8(%arg0: tensor<114688xf16> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 1, 128, 896>, tts.logical_strides = array<i64: 114688, 896, 1>, tts.parent_shape = array<i64: 114688>, tts.parent_strides = array<i64: 1>}, %arg1: tensor<128xi64> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 1, 128>, tts.logical_strides = array<i64: 128, 1>, tts.parent_shape = array<i64: 128>, tts.parent_strides = array<i64: 1>}, %arg2: tensor<136134656xf16> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 151936, 896>, tts.logical_strides = array<i64: 896, 1>, tts.parent_shape = array<i64: 136134656>, tts.parent_strides = array<i64: 1>}, %arg3: tensor<114688xf16> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 128, 896>, tts.logical_strides = array<i64: 896, 1>, tts.parent_shape = array<i64: 114688>, tts.parent_strides = array<i64: 1>}, %arg4: tensor<114688xf16> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 128, 896>, tts.logical_strides = array<i64: 896, 1>, tts.parent_shape = array<i64: 114688>, tts.parent_strides = array<i64: 1>}, %arg5: tensor<896xf16> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 896>, tts.logical_strides = array<i64: 1>, tts.parent_shape = array<i64: 896>, tts.parent_strides = array<i64: 1>}, %arg6: tensor<114688xf16> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 1, 128, 896>, tts.logical_strides = array<i64: 114688, 896, 1>, tts.parent_shape = array<i64: 114688>, tts.parent_strides = array<i64: 1>}, %arg7: i32 {tt.divisibility = 16 : i32}, %arg8: i32 {tt.divisibility = 16 : i32}) -> (tensor<114688xf16>, tensor<114688xf16>) attributes {noinline = false, tts.assume_disjoint_args, tts.assume_valid_embedding_indices, tts.embedding_index_arg = 1 : i64, tts.embedding_vocab_size = 151936 : i64, tts.grid = array<i64: 128, 1, 1>, tts.output_args = array<i64: 0, 6>} {
    %cst = stablehlo.constant dense<9.99999997E-7> : tensor<128x1xf32>
    %cst_0 = stablehlo.constant dense<8.960000e+02> : tensor<128x1xf32>
    %cst_1 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %0 = stablehlo.reshape %arg2 : (tensor<136134656xf16>) -> tensor<151936x896xf16>
    %1 = stablehlo.reshape %arg1 : (tensor<128xi64>) -> tensor<128x1xi64>
    %2 = "stablehlo.gather"(%0, %1) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1, 896>}> : (tensor<151936x896xf16>, tensor<128x1xi64>) -> tensor<128x896xf16>
    %3 = stablehlo.convert %2 : (tensor<128x896xf16>) -> tensor<128x896xf32>
    %4 = stablehlo.reshape %arg0 : (tensor<114688xf16>) -> tensor<128x896xf16>
    %5 = stablehlo.convert %4 : (tensor<128x896xf16>) -> tensor<128x896xf32>
    %6 = stablehlo.add %3, %5 : tensor<128x896xf32>
    %7 = stablehlo.reshape %arg3 : (tensor<114688xf16>) -> tensor<128x896xf16>
    %8 = stablehlo.convert %7 : (tensor<128x896xf16>) -> tensor<128x896xf32>
    %9 = stablehlo.add %6, %8 : tensor<128x896xf32>
    %10 = stablehlo.reshape %arg4 : (tensor<114688xf16>) -> tensor<128x896xf16>
    %11 = stablehlo.convert %10 : (tensor<128x896xf16>) -> tensor<128x896xf32>
    %12 = stablehlo.add %9, %11 : tensor<128x896xf32>
    %13 = stablehlo.convert %12 : (tensor<128x896xf32>) -> tensor<128x896xf16>
    %14 = stablehlo.broadcast_in_dim %arg5, dims = [1] : (tensor<896xf16>) -> tensor<128x896xf16>
    %15 = stablehlo.convert %14 : (tensor<128x896xf16>) -> tensor<128x896xf32>
    %16 = stablehlo.multiply %12, %12 : tensor<128x896xf32>
    %17 = stablehlo.reduce(%16 init: %cst_1) applies stablehlo.add across dimensions = [1] : (tensor<128x896xf32>, tensor<f32>) -> tensor<128xf32>
    %18 = stablehlo.reshape %17 : (tensor<128xf32>) -> tensor<128x1xf32>
    %19 = stablehlo.divide %18, %cst_0 : tensor<128x1xf32>
    %20 = stablehlo.add %19, %cst : tensor<128x1xf32>
    %21 = stablehlo.rsqrt %20 : tensor<128x1xf32>
    %22 = stablehlo.reshape %21 : (tensor<128x1xf32>) -> tensor<128xf32>
    %23 = stablehlo.broadcast_in_dim %22, dims = [0] : (tensor<128xf32>) -> tensor<128x896xf32>
    %24 = stablehlo.multiply %12, %23 : tensor<128x896xf32>
    %25 = stablehlo.multiply %15, %24 : tensor<128x896xf32>
    %26 = stablehlo.convert %25 : (tensor<128x896xf32>) -> tensor<128x896xf16>
    %27 = stablehlo.reshape %13 : (tensor<128x896xf16>) -> tensor<114688xf16>
    %28 = stablehlo.reshape %26 : (tensor<128x896xf16>) -> tensor<114688xf16>
    return %27, %28 : tensor<114688xf16>, tensor<114688xf16>
  }
}
