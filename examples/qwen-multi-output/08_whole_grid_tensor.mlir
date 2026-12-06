#map = affine_map<(d0, d1) -> (d0, d1)>
module {
  func.func public @triton_per_fused__to_copy__unsafe_view_add_mean_mul_pow_rsqrt_12(%arg0: tensor<114688xf16> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 1, 128, 896>, tts.logical_strides = array<i64: 114688, 896, 1>, tts.parent_shape = array<i64: 114688>, tts.parent_strides = array<i64: 1>}, %arg1: tensor<114688xf16> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 128, 896>, tts.logical_strides = array<i64: 896, 1>, tts.parent_shape = array<i64: 114688>, tts.parent_strides = array<i64: 1>}, %arg2: tensor<114688xf16> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 128, 896>, tts.logical_strides = array<i64: 896, 1>, tts.parent_shape = array<i64: 114688>, tts.parent_strides = array<i64: 1>}, %arg3: tensor<114688xf16> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 128, 896>, tts.logical_strides = array<i64: 896, 1>, tts.parent_shape = array<i64: 114688>, tts.parent_strides = array<i64: 1>}, %arg4: tensor<114688xf16> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 128, 896>, tts.logical_strides = array<i64: 896, 1>, tts.parent_shape = array<i64: 114688>, tts.parent_strides = array<i64: 1>}, %arg5: tensor<896xf16> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 896>, tts.logical_strides = array<i64: 1>, tts.parent_shape = array<i64: 896>, tts.parent_strides = array<i64: 1>}, %arg6: tensor<114688xf16> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 1, 128, 896>, tts.logical_strides = array<i64: 114688, 896, 1>, tts.parent_shape = array<i64: 114688>, tts.parent_strides = array<i64: 1>}, %arg7: i32 {tt.divisibility = 16 : i32}, %arg8: i32 {tt.divisibility = 16 : i32}) -> (tensor<114688xf16>, tensor<114688xf16>) attributes {noinline = false, tts.assume_disjoint_args, tts.grid = array<i64: 128, 1, 1>, tts.output_args = array<i64: 0, 6>} {
    %cst = arith.constant 9.99999997E-7 : f32
    %cst_0 = arith.constant 8.960000e+02 : f32
    %cst_1 = arith.constant 0.000000e+00 : f32
    %expanded = tensor.expand_shape %arg0 [[0, 1]] output_shape [128, 896] : tensor<114688xf16> into tensor<128x896xf16>
    %0 = tensor.empty() : tensor<128x896xf32>
    %1 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel"]} ins(%expanded : tensor<128x896xf16>) outs(%0 : tensor<128x896xf32>) {
    ^bb0(%in: f16, %out: f32):
      %25 = arith.extf %in : f16 to f32
      linalg.yield %25 : f32
    } -> tensor<128x896xf32>
    %expanded_2 = tensor.expand_shape %arg1 [[0, 1]] output_shape [128, 896] : tensor<114688xf16> into tensor<128x896xf16>
    %2 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel"]} ins(%expanded_2 : tensor<128x896xf16>) outs(%0 : tensor<128x896xf32>) {
    ^bb0(%in: f16, %out: f32):
      %25 = arith.extf %in : f16 to f32
      linalg.yield %25 : f32
    } -> tensor<128x896xf32>
    %3 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%1, %2 : tensor<128x896xf32>, tensor<128x896xf32>) outs(%0 : tensor<128x896xf32>) {
    ^bb0(%in: f32, %in_10: f32, %out: f32):
      %25 = arith.addf %in, %in_10 : f32
      linalg.yield %25 : f32
    } -> tensor<128x896xf32>
    %expanded_3 = tensor.expand_shape %arg2 [[0, 1]] output_shape [128, 896] : tensor<114688xf16> into tensor<128x896xf16>
    %4 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel"]} ins(%expanded_3 : tensor<128x896xf16>) outs(%0 : tensor<128x896xf32>) {
    ^bb0(%in: f16, %out: f32):
      %25 = arith.extf %in : f16 to f32
      linalg.yield %25 : f32
    } -> tensor<128x896xf32>
    %5 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%3, %4 : tensor<128x896xf32>, tensor<128x896xf32>) outs(%0 : tensor<128x896xf32>) {
    ^bb0(%in: f32, %in_10: f32, %out: f32):
      %25 = arith.addf %in, %in_10 : f32
      linalg.yield %25 : f32
    } -> tensor<128x896xf32>
    %expanded_4 = tensor.expand_shape %arg3 [[0, 1]] output_shape [128, 896] : tensor<114688xf16> into tensor<128x896xf16>
    %6 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel"]} ins(%expanded_4 : tensor<128x896xf16>) outs(%0 : tensor<128x896xf32>) {
    ^bb0(%in: f16, %out: f32):
      %25 = arith.extf %in : f16 to f32
      linalg.yield %25 : f32
    } -> tensor<128x896xf32>
    %7 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%5, %6 : tensor<128x896xf32>, tensor<128x896xf32>) outs(%0 : tensor<128x896xf32>) {
    ^bb0(%in: f32, %in_10: f32, %out: f32):
      %25 = arith.addf %in, %in_10 : f32
      linalg.yield %25 : f32
    } -> tensor<128x896xf32>
    %expanded_5 = tensor.expand_shape %arg4 [[0, 1]] output_shape [128, 896] : tensor<114688xf16> into tensor<128x896xf16>
    %8 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel"]} ins(%expanded_5 : tensor<128x896xf16>) outs(%0 : tensor<128x896xf32>) {
    ^bb0(%in: f16, %out: f32):
      %25 = arith.extf %in : f16 to f32
      linalg.yield %25 : f32
    } -> tensor<128x896xf32>
    %9 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%7, %8 : tensor<128x896xf32>, tensor<128x896xf32>) outs(%0 : tensor<128x896xf32>) {
    ^bb0(%in: f32, %in_10: f32, %out: f32):
      %25 = arith.addf %in, %in_10 : f32
      linalg.yield %25 : f32
    } -> tensor<128x896xf32>
    %10 = tensor.empty() : tensor<128x896xf16>
    %11 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel"]} ins(%9 : tensor<128x896xf32>) outs(%10 : tensor<128x896xf16>) {
    ^bb0(%in: f32, %out: f16):
      %25 = arith.truncf %in : f32 to f16
      linalg.yield %25 : f16
    } -> tensor<128x896xf16>
    %broadcasted = linalg.broadcast ins(%arg5 : tensor<896xf16>) outs(%10 : tensor<128x896xf16>) dimensions = [0]
    %12 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel"]} ins(%broadcasted : tensor<128x896xf16>) outs(%0 : tensor<128x896xf32>) {
    ^bb0(%in: f16, %out: f32):
      %25 = arith.extf %in : f16 to f32
      linalg.yield %25 : f32
    } -> tensor<128x896xf32>
    %13 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%9, %9 : tensor<128x896xf32>, tensor<128x896xf32>) outs(%0 : tensor<128x896xf32>) {
    ^bb0(%in: f32, %in_10: f32, %out: f32):
      %25 = arith.mulf %in, %in_10 : f32
      linalg.yield %25 : f32
    } -> tensor<128x896xf32>
    %14 = tensor.empty() : tensor<128xf32>
    %15 = linalg.fill ins(%cst_1 : f32) outs(%14 : tensor<128xf32>) -> tensor<128xf32>
    %reduced = linalg.reduce ins(%13 : tensor<128x896xf32>) outs(%15 : tensor<128xf32>) dimensions = [1]
      (%in: f32, %init: f32) {
        %25 = arith.addf %in, %init : f32
        linalg.yield %25 : f32
      }
    %expanded_6 = tensor.expand_shape %reduced [[0, 1]] output_shape [128, 1] : tensor<128xf32> into tensor<128x1xf32>
    %16 = tensor.empty() : tensor<128x1xf32>
    %17 = linalg.fill ins(%cst_0 : f32) outs(%16 : tensor<128x1xf32>) -> tensor<128x1xf32>
    %18 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%expanded_6, %17 : tensor<128x1xf32>, tensor<128x1xf32>) outs(%16 : tensor<128x1xf32>) {
    ^bb0(%in: f32, %in_10: f32, %out: f32):
      %25 = arith.divf %in, %in_10 : f32
      linalg.yield %25 : f32
    } -> tensor<128x1xf32>
    %19 = linalg.fill ins(%cst : f32) outs(%16 : tensor<128x1xf32>) -> tensor<128x1xf32>
    %20 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%18, %19 : tensor<128x1xf32>, tensor<128x1xf32>) outs(%16 : tensor<128x1xf32>) {
    ^bb0(%in: f32, %in_10: f32, %out: f32):
      %25 = arith.addf %in, %in_10 : f32
      linalg.yield %25 : f32
    } -> tensor<128x1xf32>
    %21 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel"]} ins(%20 : tensor<128x1xf32>) outs(%16 : tensor<128x1xf32>) {
    ^bb0(%in: f32, %out: f32):
      %25 = math.rsqrt %in : f32
      linalg.yield %25 : f32
    } -> tensor<128x1xf32>
    %collapsed = tensor.collapse_shape %21 [[0, 1]] : tensor<128x1xf32> into tensor<128xf32>
    %broadcasted_7 = linalg.broadcast ins(%collapsed : tensor<128xf32>) outs(%0 : tensor<128x896xf32>) dimensions = [1]
    %22 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%9, %broadcasted_7 : tensor<128x896xf32>, tensor<128x896xf32>) outs(%0 : tensor<128x896xf32>) {
    ^bb0(%in: f32, %in_10: f32, %out: f32):
      %25 = arith.mulf %in, %in_10 : f32
      linalg.yield %25 : f32
    } -> tensor<128x896xf32>
    %23 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%12, %22 : tensor<128x896xf32>, tensor<128x896xf32>) outs(%0 : tensor<128x896xf32>) {
    ^bb0(%in: f32, %in_10: f32, %out: f32):
      %25 = arith.mulf %in, %in_10 : f32
      linalg.yield %25 : f32
    } -> tensor<128x896xf32>
    %24 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel"]} ins(%23 : tensor<128x896xf32>) outs(%10 : tensor<128x896xf16>) {
    ^bb0(%in: f32, %out: f16):
      %25 = arith.truncf %in : f32 to f16
      linalg.yield %25 : f16
    } -> tensor<128x896xf16>
    %collapsed_8 = tensor.collapse_shape %11 [[0, 1]] : tensor<128x896xf16> into tensor<114688xf16>
    %collapsed_9 = tensor.collapse_shape %24 [[0, 1]] : tensor<128x896xf16> into tensor<114688xf16>
    return %collapsed_8, %collapsed_9 : tensor<114688xf16>, tensor<114688xf16>
  }
}
