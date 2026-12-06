module {
  func.func public @main(%arg0: tensor<128xi64>, %arg1: tensor<136134656xf16>, %arg2: tensor<114688xf16>, %arg3: tensor<114688xf16>, %arg4: tensor<896xf16>) -> tensor<114688xf16> {
    %cst = stablehlo.constant dense<9.99999997E-7> : tensor<128x1xf32>
    %cst_0 = stablehlo.constant dense<8.960000e+02> : tensor<128x1xf32>
    %cst_1 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %0 = stablehlo.broadcast_in_dim %arg4, dims = [1] : (tensor<896xf16>) -> tensor<128x896xf16>
    %1 = stablehlo.convert %0 : (tensor<128x896xf16>) -> tensor<128x896xf32>
    %2 = stablehlo.reshape %arg1 : (tensor<136134656xf16>) -> tensor<151936x896xf16>
    %3 = stablehlo.reshape %arg0 : (tensor<128xi64>) -> tensor<128x1xi64>
    %litert_embedding_table_bits = "stablehlo.bitcast_convert"(%2) : (tensor<151936x896xf16>) -> tensor<151936x896xi16>
    %litert_embedding_result_bits = "stablehlo.gather"(%litert_embedding_table_bits, %3) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1, 896>}> : (tensor<151936x896xi16>, tensor<128x1xi64>) -> tensor<128x896xi16>
    %4 = "stablehlo.bitcast_convert"(%litert_embedding_result_bits) : (tensor<128x896xi16>) -> tensor<128x896xf16>
    %5 = stablehlo.convert %4 : (tensor<128x896xf16>) -> tensor<128x896xf32>
    %6 = stablehlo.reshape %arg2 : (tensor<114688xf16>) -> tensor<128x896xf16>
    %7 = stablehlo.convert %6 : (tensor<128x896xf16>) -> tensor<128x896xf32>
    %8 = stablehlo.add %5, %7 : tensor<128x896xf32>
    %9 = stablehlo.reshape %arg3 : (tensor<114688xf16>) -> tensor<128x896xf16>
    %10 = stablehlo.convert %9 : (tensor<128x896xf16>) -> tensor<128x896xf32>
    %11 = stablehlo.add %8, %10 : tensor<128x896xf32>
    %12 = stablehlo.multiply %11, %11 : tensor<128x896xf32>
    %13 = stablehlo.reduce(%12 init: %cst_1) applies stablehlo.add across dimensions = [1] : (tensor<128x896xf32>, tensor<f32>) -> tensor<128xf32>
    %14 = stablehlo.reshape %13 : (tensor<128xf32>) -> tensor<128x1xf32>
    %15 = stablehlo.divide %14, %cst_0 : tensor<128x1xf32>
    %16 = stablehlo.add %15, %cst : tensor<128x1xf32>
    %17 = stablehlo.rsqrt %16 : tensor<128x1xf32>
    %18 = stablehlo.reshape %17 : (tensor<128x1xf32>) -> tensor<128xf32>
    %19 = stablehlo.broadcast_in_dim %18, dims = [0] : (tensor<128xf32>) -> tensor<128x896xf32>
    %20 = stablehlo.multiply %11, %19 : tensor<128x896xf32>
    %21 = stablehlo.multiply %1, %20 : tensor<128x896xf32>
    %22 = stablehlo.convert %21 : (tensor<128x896xf32>) -> tensor<128x896xf16>
    %23 = stablehlo.reshape %22 : (tensor<128x896xf16>) -> tensor<114688xf16>
    return %23 : tensor<114688xf16>
  }
}
