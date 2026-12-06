module {
  func.func public @main(%arg0: tensor<114688xf16>, %arg1: tensor<128xi64>, %arg2: tensor<136134656xf16>, %arg3: tensor<114688xf16>, %arg4: tensor<114688xf16>, %arg5: tensor<896xf16>) -> (tensor<114688xf16>, tensor<114688xf16>) {
    %cst = stablehlo.constant dense<9.99999997E-7> : tensor<128x1xf32>
    %cst_0 = stablehlo.constant dense<8.960000e+02> : tensor<128x1xf32>
    %cst_1 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %0 = stablehlo.reshape %arg2 : (tensor<136134656xf16>) -> tensor<151936x896xf16>
    %1 = stablehlo.reshape %arg1 : (tensor<128xi64>) -> tensor<128x1xi64>
    %litert_embedding_table_bits = "stablehlo.bitcast_convert"(%0) : (tensor<151936x896xf16>) -> tensor<151936x896xi16>
    %litert_embedding_result_bits = "stablehlo.gather"(%litert_embedding_table_bits, %1) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1, 896>}> : (tensor<151936x896xi16>, tensor<128x1xi64>) -> tensor<128x896xi16>
    %2 = "stablehlo.bitcast_convert"(%litert_embedding_result_bits) : (tensor<128x896xi16>) -> tensor<128x896xf16>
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
