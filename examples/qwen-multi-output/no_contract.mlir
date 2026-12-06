#map = affine_map<(d0) -> (d0)>
#map1 = affine_map<(d0, d1) -> (d0, d1)>
#map2 = affine_map<(d0, d1) -> (0, 0)>
module {
  tt.func public @triton_per_fused__to_copy__unsafe_view_add_mean_mul_pow_rsqrt_12(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 1, 128, 896>, tts.logical_strides = array<i64: 114688, 896, 1>, tts.parent_shape = array<i64: 114688>, tts.parent_strides = array<i64: 1>}, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 128, 896>, tts.logical_strides = array<i64: 896, 1>, tts.parent_shape = array<i64: 114688>, tts.parent_strides = array<i64: 1>}, %arg2: !tt.ptr<f16> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 128, 896>, tts.logical_strides = array<i64: 896, 1>, tts.parent_shape = array<i64: 114688>, tts.parent_strides = array<i64: 1>}, %arg3: !tt.ptr<f16> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 128, 896>, tts.logical_strides = array<i64: 896, 1>, tts.parent_shape = array<i64: 114688>, tts.parent_strides = array<i64: 1>}, %arg4: !tt.ptr<f16> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 128, 896>, tts.logical_strides = array<i64: 896, 1>, tts.parent_shape = array<i64: 114688>, tts.parent_strides = array<i64: 1>}, %arg5: !tt.ptr<f16> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 896>, tts.logical_strides = array<i64: 1>, tts.parent_shape = array<i64: 896>, tts.parent_strides = array<i64: 1>}, %arg6: !tt.ptr<f16> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 1, 128, 896>, tts.logical_strides = array<i64: 114688, 896, 1>, tts.parent_shape = array<i64: 114688>, tts.parent_strides = array<i64: 1>}, %arg7: i32 {tt.divisibility = 16 : i32}, %arg8: i32 {tt.divisibility = 16 : i32}) attributes {noinline = false, tts.grid = array<i64: 128, 1, 1>} {
    %cst = arith.constant 0.000000e+00 : f32
    %cst_0 = arith.constant 8.960000e+02 : f32
    %cst_1 = arith.constant 0.000000e+00 : f16
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c896 = arith.constant 896 : index
    %c896_i32 = arith.constant 896 : i32
    %c128_i32 = arith.constant 128 : i32
    %cst_2 = arith.constant 9.99999997E-7 : f32
    %0 = tensor.empty() : tensor<1x1xf32>
    %1 = linalg.fill ins(%cst_2 : f32) outs(%0 : tensor<1x1xf32>) -> tensor<1x1xf32>
    %2 = linalg.fill ins(%cst_0 : f32) outs(%0 : tensor<1x1xf32>) -> tensor<1x1xf32>
    %3 = tensor.empty() : tensor<1x1024xf32>
    %4 = linalg.fill ins(%cst : f32) outs(%3 : tensor<1x1024xf32>) -> tensor<1x1024xf32>
    %5 = tensor.empty() : tensor<1x1024xi32>
    %6 = linalg.fill ins(%c896_i32 : i32) outs(%5 : tensor<1x1024xi32>) -> tensor<1x1024xi32>
    %7 = tt.get_program_id x : i32
    %8 = arith.cmpi slt, %7, %c128_i32 : i32
    %9 = tensor.empty() : tensor<1024xi32>
    %10 = linalg.generic {indexing_maps = [#map], iterator_types = ["parallel"]} outs(%9 : tensor<1024xi32>) {
    ^bb0(%out: i32):
      %56 = linalg.index 0 : index
      %57 = arith.index_cast %56 : index to i32
      linalg.yield %57 : i32
    } -> tensor<1024xi32>
    %expanded = tensor.expand_shape %10 [[0, 1]] output_shape [1, 1024] : tensor<1024xi32> into tensor<1x1024xi32>
    %11 = tensor.empty() : tensor<1x1024xi1>
    %12 = linalg.generic {indexing_maps = [#map1, #map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%expanded, %6 : tensor<1x1024xi32>, tensor<1x1024xi32>) outs(%11 : tensor<1x1024xi1>) {
    ^bb0(%in: i32, %in_4: i32, %out: i1):
      %56 = arith.cmpi slt, %in, %in_4 : i32
      linalg.yield %56 : i1
    } -> tensor<1x1024xi1>
    %13 = arith.muli %7, %c896_i32 : i32
    %14 = arith.index_cast %13 : i32 to index
    %15 = tts.make_tptr %arg0 to sizes: [1, 1024], strides: [0, 1], offsets: [%14, 0], shape: [0, 0], order: [] : <f16> to tensor<1x1024x!tt.ptr<f16>>
    %16 = linalg.fill ins(%8 : i1) outs(%11 : tensor<1x1024xi1>) -> tensor<1x1024xi1>
    %17 = linalg.generic {indexing_maps = [#map1, #map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%12, %16 : tensor<1x1024xi1>, tensor<1x1024xi1>) outs(%12 : tensor<1x1024xi1>) {
    ^bb0(%in: i1, %in_4: i1, %out: i1):
      %56 = arith.andi %in, %in_4 : i1
      linalg.yield %56 : i1
    } -> tensor<1x1024xi1>
    %18 = arith.select %8, %c1, %c0 : index
    %19 = arith.select %8, %c896, %c0 : index
    %20 = "tts.load"(%15, %18, %19, %cst_1) <{operandSegmentSizes = array<i32: 1, 2, 1>, static_mask_dims = array<i64: -9223372036854775808, -9223372036854775808>}> : (tensor<1x1024x!tt.ptr<f16>>, index, index, f16) -> tensor<1x1024xf16>
    %21 = linalg.generic {indexing_maps = [#map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%20 : tensor<1x1024xf16>) outs(%3 : tensor<1x1024xf32>) {
    ^bb0(%in: f16, %out: f32):
      %56 = arith.extf %in : f16 to f32
      linalg.yield %56 : f32
    } -> tensor<1x1024xf32>
    %22 = tts.make_tptr %arg1 to sizes: [1, 1024], strides: [0, 1], offsets: [%14, 0], shape: [0, 0], order: [] : <f16> to tensor<1x1024x!tt.ptr<f16>>
    %23 = "tts.load"(%22, %18, %19, %cst_1) <{operandSegmentSizes = array<i32: 1, 2, 1>, static_mask_dims = array<i64: -9223372036854775808, -9223372036854775808>}> : (tensor<1x1024x!tt.ptr<f16>>, index, index, f16) -> tensor<1x1024xf16>
    %24 = linalg.generic {indexing_maps = [#map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%23 : tensor<1x1024xf16>) outs(%3 : tensor<1x1024xf32>) {
    ^bb0(%in: f16, %out: f32):
      %56 = arith.extf %in : f16 to f32
      linalg.yield %56 : f32
    } -> tensor<1x1024xf32>
    %25 = tts.make_tptr %arg2 to sizes: [1, 1024], strides: [0, 1], offsets: [%14, 0], shape: [0, 0], order: [] : <f16> to tensor<1x1024x!tt.ptr<f16>>
    %26 = "tts.load"(%25, %18, %19, %cst_1) <{operandSegmentSizes = array<i32: 1, 2, 1>, static_mask_dims = array<i64: -9223372036854775808, -9223372036854775808>}> : (tensor<1x1024x!tt.ptr<f16>>, index, index, f16) -> tensor<1x1024xf16>
    %27 = linalg.generic {indexing_maps = [#map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%26 : tensor<1x1024xf16>) outs(%3 : tensor<1x1024xf32>) {
    ^bb0(%in: f16, %out: f32):
      %56 = arith.extf %in : f16 to f32
      linalg.yield %56 : f32
    } -> tensor<1x1024xf32>
    %28 = tts.make_tptr %arg3 to sizes: [1, 1024], strides: [0, 1], offsets: [%14, 0], shape: [0, 0], order: [] : <f16> to tensor<1x1024x!tt.ptr<f16>>
    %29 = "tts.load"(%28, %18, %19, %cst_1) <{operandSegmentSizes = array<i32: 1, 2, 1>, static_mask_dims = array<i64: -9223372036854775808, -9223372036854775808>}> : (tensor<1x1024x!tt.ptr<f16>>, index, index, f16) -> tensor<1x1024xf16>
    %30 = linalg.generic {indexing_maps = [#map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%29 : tensor<1x1024xf16>) outs(%3 : tensor<1x1024xf32>) {
    ^bb0(%in: f16, %out: f32):
      %56 = arith.extf %in : f16 to f32
      linalg.yield %56 : f32
    } -> tensor<1x1024xf32>
    %31 = tts.make_tptr %arg4 to sizes: [1, 1024], strides: [0, 1], offsets: [%14, 0], shape: [0, 0], order: [] : <f16> to tensor<1x1024x!tt.ptr<f16>>
    %32 = "tts.load"(%31, %18, %19, %cst_1) <{operandSegmentSizes = array<i32: 1, 2, 1>, static_mask_dims = array<i64: -9223372036854775808, -9223372036854775808>}> : (tensor<1x1024x!tt.ptr<f16>>, index, index, f16) -> tensor<1x1024xf16>
    %33 = linalg.generic {indexing_maps = [#map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%32 : tensor<1x1024xf16>) outs(%3 : tensor<1x1024xf32>) {
    ^bb0(%in: f16, %out: f32):
      %56 = arith.extf %in : f16 to f32
      linalg.yield %56 : f32
    } -> tensor<1x1024xf32>
    %34 = tts.make_tptr %arg5 to sizes: [1, 1024], strides: [0, 1], offsets: [0, 0], shape: [0, 0], order: [] : <f16> to tensor<1x1024x!tt.ptr<f16>>
    %35 = "tts.load"(%34, %cst_1) <{operandSegmentSizes = array<i32: 1, 0, 1>, static_mask_dims = array<i64: 1, 896>}> : (tensor<1x1024x!tt.ptr<f16>>, f16) -> tensor<1x1024xf16>
    %36 = linalg.generic {indexing_maps = [#map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%35 : tensor<1x1024xf16>) outs(%3 : tensor<1x1024xf32>) {
    ^bb0(%in: f16, %out: f32):
      %56 = arith.extf %in : f16 to f32
      linalg.yield %56 : f32
    } -> tensor<1x1024xf32>
    %37 = linalg.generic {indexing_maps = [#map1, #map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%21, %24 : tensor<1x1024xf32>, tensor<1x1024xf32>) outs(%21 : tensor<1x1024xf32>) {
    ^bb0(%in: f32, %in_4: f32, %out: f32):
      %56 = arith.addf %in, %in_4 : f32
      linalg.yield %56 : f32
    } -> tensor<1x1024xf32>
    %38 = linalg.generic {indexing_maps = [#map1, #map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%37, %27 : tensor<1x1024xf32>, tensor<1x1024xf32>) outs(%37 : tensor<1x1024xf32>) {
    ^bb0(%in: f32, %in_4: f32, %out: f32):
      %56 = arith.addf %in, %in_4 : f32
      linalg.yield %56 : f32
    } -> tensor<1x1024xf32>
    %39 = linalg.generic {indexing_maps = [#map1, #map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%38, %30 : tensor<1x1024xf32>, tensor<1x1024xf32>) outs(%38 : tensor<1x1024xf32>) {
    ^bb0(%in: f32, %in_4: f32, %out: f32):
      %56 = arith.addf %in, %in_4 : f32
      linalg.yield %56 : f32
    } -> tensor<1x1024xf32>
    %40 = linalg.generic {indexing_maps = [#map1, #map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%39, %33 : tensor<1x1024xf32>, tensor<1x1024xf32>) outs(%39 : tensor<1x1024xf32>) {
    ^bb0(%in: f32, %in_4: f32, %out: f32):
      %56 = arith.addf %in, %in_4 : f32
      linalg.yield %56 : f32
    } -> tensor<1x1024xf32>
    %41 = linalg.generic {indexing_maps = [#map1, #map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%40, %40 : tensor<1x1024xf32>, tensor<1x1024xf32>) outs(%40 : tensor<1x1024xf32>) {
    ^bb0(%in: f32, %in_4: f32, %out: f32):
      %56 = arith.mulf %in, %in_4 : f32
      linalg.yield %56 : f32
    } -> tensor<1x1024xf32>
    %42 = linalg.generic {indexing_maps = [#map1, #map1, #map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%17, %41, %4 : tensor<1x1024xi1>, tensor<1x1024xf32>, tensor<1x1024xf32>) outs(%41 : tensor<1x1024xf32>) {
    ^bb0(%in: i1, %in_4: f32, %in_5: f32, %out: f32):
      %56 = arith.select %in, %in_4, %in_5 : f32
      linalg.yield %56 : f32
    } -> tensor<1x1024xf32>
    %43 = tensor.empty() : tensor<1024x1xf32>
    %transposed = linalg.transpose ins(%42 : tensor<1x1024xf32>) outs(%43 : tensor<1024x1xf32>) permutation = [1, 0]
    %44 = tensor.empty() : tensor<1xf32>
    %45 = linalg.fill ins(%cst : f32) outs(%44 : tensor<1xf32>) -> tensor<1xf32>
    %reduced = linalg.reduce ins(%transposed : tensor<1024x1xf32>) outs(%45 : tensor<1xf32>) dimensions = [0]
      (%in: f32, %init: f32) {
        %56 = arith.addf %in, %init : f32
        linalg.yield %56 : f32
      }
    %expanded_3 = tensor.expand_shape %reduced [[0, 1]] output_shape [1, 1] : tensor<1xf32> into tensor<1x1xf32>
    %46 = linalg.generic {indexing_maps = [#map1, #map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%expanded_3, %2 : tensor<1x1xf32>, tensor<1x1xf32>) outs(%expanded_3 : tensor<1x1xf32>) {
    ^bb0(%in: f32, %in_4: f32, %out: f32):
      %56 = arith.divf %in, %in_4 : f32
      linalg.yield %56 : f32
    } -> tensor<1x1xf32>
    %47 = linalg.generic {indexing_maps = [#map1, #map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%46, %1 : tensor<1x1xf32>, tensor<1x1xf32>) outs(%46 : tensor<1x1xf32>) {
    ^bb0(%in: f32, %in_4: f32, %out: f32):
      %56 = arith.addf %in, %in_4 : f32
      linalg.yield %56 : f32
    } -> tensor<1x1xf32>
    %48 = linalg.generic {indexing_maps = [#map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%47 : tensor<1x1xf32>) outs(%47 : tensor<1x1xf32>) {
    ^bb0(%in: f32, %out: f32):
      %56 = math.rsqrt %in : f32
      linalg.yield %56 : f32
    } -> tensor<1x1xf32>
    %49 = linalg.generic {indexing_maps = [#map2, #map1], iterator_types = ["parallel", "parallel"]} ins(%48 : tensor<1x1xf32>) outs(%3 : tensor<1x1024xf32>) attrs =  {broadcastDims = array<i64: 1>} {
    ^bb0(%in: f32, %out: f32):
      linalg.yield %in : f32
    } -> tensor<1x1024xf32>
    %50 = linalg.generic {indexing_maps = [#map1, #map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%40, %49 : tensor<1x1024xf32>, tensor<1x1024xf32>) outs(%40 : tensor<1x1024xf32>) {
    ^bb0(%in: f32, %in_4: f32, %out: f32):
      %56 = arith.mulf %in, %in_4 : f32
      linalg.yield %56 : f32
    } -> tensor<1x1024xf32>
    %51 = linalg.generic {indexing_maps = [#map1, #map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%36, %50 : tensor<1x1024xf32>, tensor<1x1024xf32>) outs(%36 : tensor<1x1024xf32>) {
    ^bb0(%in: f32, %in_4: f32, %out: f32):
      %56 = arith.mulf %in, %in_4 : f32
      linalg.yield %56 : f32
    } -> tensor<1x1024xf32>
    %52 = tensor.empty() : tensor<1x1024xf16>
    %53 = linalg.generic {indexing_maps = [#map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%40 : tensor<1x1024xf32>) outs(%52 : tensor<1x1024xf16>) {
    ^bb0(%in: f32, %out: f16):
      %56 = arith.truncf %in : f32 to f16
      linalg.yield %56 : f16
    } -> tensor<1x1024xf16>
    "tts.store"(%15, %53, %18, %19) <{static_mask_dims = array<i64: -9223372036854775808, -9223372036854775808>}> : (tensor<1x1024x!tt.ptr<f16>>, tensor<1x1024xf16>, index, index) -> ()
    %54 = tts.make_tptr %arg6 to sizes: [1, 1024], strides: [0, 1], offsets: [%14, 0], shape: [0, 0], order: [] : <f16> to tensor<1x1024x!tt.ptr<f16>>
    %55 = linalg.generic {indexing_maps = [#map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%51 : tensor<1x1024xf32>) outs(%52 : tensor<1x1024xf16>) {
    ^bb0(%in: f32, %out: f16):
      %56 = arith.truncf %in : f32 to f16
      linalg.yield %56 : f16
    } -> tensor<1x1024xf16>
    "tts.store"(%54, %55, %18, %19) <{static_mask_dims = array<i64: -9223372036854775808, -9223372036854775808>}> : (tensor<1x1024x!tt.ptr<f16>>, tensor<1x1024xf16>, index, index) -> ()
    tt.return
  }
}
