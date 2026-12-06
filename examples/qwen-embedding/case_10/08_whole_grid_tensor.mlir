#map = affine_map<(d0, d1) -> (d0, d1)>
module {
  func.func public @triton_per_fused__to_copy__unsafe_view_add_embedding_mean_mul_pow_rsqrt_7(%arg0: tensor<128xi64> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 1, 128>, tts.logical_strides = array<i64: 128, 1>, tts.parent_shape = array<i64: 128>, tts.parent_strides = array<i64: 1>}, %arg1: tensor<136134656xf16> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 151936, 896>, tts.logical_strides = array<i64: 896, 1>, tts.parent_shape = array<i64: 136134656>, tts.parent_strides = array<i64: 1>}, %arg2: tensor<114688xf16> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 128, 896>, tts.logical_strides = array<i64: 896, 1>, tts.parent_shape = array<i64: 114688>, tts.parent_strides = array<i64: 1>}, %arg3: tensor<114688xf16> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 128, 896>, tts.logical_strides = array<i64: 896, 1>, tts.parent_shape = array<i64: 114688>, tts.parent_strides = array<i64: 1>}, %arg4: tensor<896xf16> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 896>, tts.logical_strides = array<i64: 1>, tts.parent_shape = array<i64: 896>, tts.parent_strides = array<i64: 1>}, %arg5: tensor<114688xf16> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 1, 128, 896>, tts.logical_strides = array<i64: 114688, 896, 1>, tts.parent_shape = array<i64: 114688>, tts.parent_strides = array<i64: 1>}, %arg6: i32 {tt.divisibility = 16 : i32}, %arg7: i32 {tt.divisibility = 16 : i32}) -> tensor<114688xf16> attributes {noinline = false, tts.assume_disjoint_args, tts.assume_valid_embedding_indices, tts.embedding_index_arg = 0 : i64, tts.embedding_vocab_size = 151936 : i64, tts.grid = array<i64: 128, 1, 1>} {
    %cst = arith.constant 9.99999997E-7 : f32
    %cst_0 = arith.constant 8.960000e+02 : f32
    %cst_1 = arith.constant 0.000000e+00 : f32
    %0 = tensor.empty() : tensor<128x896xf16>
    %broadcasted = linalg.broadcast ins(%arg4 : tensor<896xf16>) outs(%0 : tensor<128x896xf16>) dimensions = [0]
    %1 = tensor.empty() : tensor<128x896xf32>
    %2 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel"]} ins(%broadcasted : tensor<128x896xf16>) outs(%1 : tensor<128x896xf32>) {
    ^bb0(%in: f16, %out: f32):
      %20 = arith.extf %in : f16 to f32
      linalg.yield %20 : f32
    } -> tensor<128x896xf32>
    %expanded = tensor.expand_shape %arg1 [[0, 1]] output_shape [151936, 896] : tensor<136134656xf16> into tensor<151936x896xf16>
    %expanded_2 = tensor.expand_shape %arg0 [[0, 1]] output_shape [128, 1] : tensor<128xi64> into tensor<128x1xi64>
    %gather = tensor.gather %expanded[%expanded_2] gather_dims([0]) : (tensor<151936x896xf16>, tensor<128x1xi64>) -> tensor<128x896xf16>
    %3 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel"]} ins(%gather : tensor<128x896xf16>) outs(%1 : tensor<128x896xf32>) {
    ^bb0(%in: f16, %out: f32):
      %20 = arith.extf %in : f16 to f32
      linalg.yield %20 : f32
    } -> tensor<128x896xf32>
    %expanded_3 = tensor.expand_shape %arg2 [[0, 1]] output_shape [128, 896] : tensor<114688xf16> into tensor<128x896xf16>
    %4 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel"]} ins(%expanded_3 : tensor<128x896xf16>) outs(%1 : tensor<128x896xf32>) {
    ^bb0(%in: f16, %out: f32):
      %20 = arith.extf %in : f16 to f32
      linalg.yield %20 : f32
    } -> tensor<128x896xf32>
    %5 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%3, %4 : tensor<128x896xf32>, tensor<128x896xf32>) outs(%1 : tensor<128x896xf32>) {
    ^bb0(%in: f32, %in_8: f32, %out: f32):
      %20 = arith.addf %in, %in_8 : f32
      linalg.yield %20 : f32
    } -> tensor<128x896xf32>
    %expanded_4 = tensor.expand_shape %arg3 [[0, 1]] output_shape [128, 896] : tensor<114688xf16> into tensor<128x896xf16>
    %6 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel"]} ins(%expanded_4 : tensor<128x896xf16>) outs(%1 : tensor<128x896xf32>) {
    ^bb0(%in: f16, %out: f32):
      %20 = arith.extf %in : f16 to f32
      linalg.yield %20 : f32
    } -> tensor<128x896xf32>
    %7 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%5, %6 : tensor<128x896xf32>, tensor<128x896xf32>) outs(%1 : tensor<128x896xf32>) {
    ^bb0(%in: f32, %in_8: f32, %out: f32):
      %20 = arith.addf %in, %in_8 : f32
      linalg.yield %20 : f32
    } -> tensor<128x896xf32>
    %8 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%7, %7 : tensor<128x896xf32>, tensor<128x896xf32>) outs(%1 : tensor<128x896xf32>) {
    ^bb0(%in: f32, %in_8: f32, %out: f32):
      %20 = arith.mulf %in, %in_8 : f32
      linalg.yield %20 : f32
    } -> tensor<128x896xf32>
    %9 = tensor.empty() : tensor<128xf32>
    %10 = linalg.fill ins(%cst_1 : f32) outs(%9 : tensor<128xf32>) -> tensor<128xf32>
    %reduced = linalg.reduce ins(%8 : tensor<128x896xf32>) outs(%10 : tensor<128xf32>) dimensions = [1]
      (%in: f32, %init: f32) {
        %20 = arith.addf %in, %init : f32
        linalg.yield %20 : f32
      }
    %expanded_5 = tensor.expand_shape %reduced [[0, 1]] output_shape [128, 1] : tensor<128xf32> into tensor<128x1xf32>
    %11 = tensor.empty() : tensor<128x1xf32>
    %12 = linalg.fill ins(%cst_0 : f32) outs(%11 : tensor<128x1xf32>) -> tensor<128x1xf32>
    %13 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%expanded_5, %12 : tensor<128x1xf32>, tensor<128x1xf32>) outs(%11 : tensor<128x1xf32>) {
    ^bb0(%in: f32, %in_8: f32, %out: f32):
      %20 = arith.divf %in, %in_8 : f32
      linalg.yield %20 : f32
    } -> tensor<128x1xf32>
    %14 = linalg.fill ins(%cst : f32) outs(%11 : tensor<128x1xf32>) -> tensor<128x1xf32>
    %15 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%13, %14 : tensor<128x1xf32>, tensor<128x1xf32>) outs(%11 : tensor<128x1xf32>) {
    ^bb0(%in: f32, %in_8: f32, %out: f32):
      %20 = arith.addf %in, %in_8 : f32
      linalg.yield %20 : f32
    } -> tensor<128x1xf32>
    %16 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel"]} ins(%15 : tensor<128x1xf32>) outs(%11 : tensor<128x1xf32>) {
    ^bb0(%in: f32, %out: f32):
      %20 = math.rsqrt %in : f32
      linalg.yield %20 : f32
    } -> tensor<128x1xf32>
    %collapsed = tensor.collapse_shape %16 [[0, 1]] : tensor<128x1xf32> into tensor<128xf32>
    %broadcasted_6 = linalg.broadcast ins(%collapsed : tensor<128xf32>) outs(%1 : tensor<128x896xf32>) dimensions = [1]
    %17 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%7, %broadcasted_6 : tensor<128x896xf32>, tensor<128x896xf32>) outs(%1 : tensor<128x896xf32>) {
    ^bb0(%in: f32, %in_8: f32, %out: f32):
      %20 = arith.mulf %in, %in_8 : f32
      linalg.yield %20 : f32
    } -> tensor<128x896xf32>
    %18 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%2, %17 : tensor<128x896xf32>, tensor<128x896xf32>) outs(%1 : tensor<128x896xf32>) {
    ^bb0(%in: f32, %in_8: f32, %out: f32):
      %20 = arith.mulf %in, %in_8 : f32
      linalg.yield %20 : f32
    } -> tensor<128x896xf32>
    %19 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel"]} ins(%18 : tensor<128x896xf32>) outs(%0 : tensor<128x896xf16>) {
    ^bb0(%in: f32, %out: f16):
      %20 = arith.truncf %in : f32 to f16
      linalg.yield %20 : f16
    } -> tensor<128x896xf16>
    %collapsed_7 = tensor.collapse_shape %19 [[0, 1]] : tensor<128x896xf16> into tensor<114688xf16>
    return %collapsed_7 : tensor<114688xf16>
  }
}
