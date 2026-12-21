#map = affine_map<(d0) -> (d0)>
module {
  func.func @_swiglustep_and_mul_kernel(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 16, 2048>, tts.parent_shape = array<i64: 32768>, tts.parent_strides = array<i64: 1>}, %arg1: i32 {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<f16> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 16, 4096>, tts.parent_shape = array<i64: 65536>, tts.parent_strides = array<i64: 1>}, %arg3: i32 {tt.divisibility = 16 : i32}, %arg4: i32, %arg5: i32, %arg6: i32, %arg7: i32, %arg8: i32, %arg9: i32) {
    %c1024_i32 = arith.constant 1024 : i32
    %cst = arith.constant 7.000000e+00 : f32
    %cst_0 = arith.constant -7.000000e+00 : f32
    %c2048 = arith.constant 2048 : index
    %c1024 = arith.constant 1024 : index
    %c4096_i64 = arith.constant 4096 : i64
    %c2048_i64 = arith.constant 2048 : i64
    %cst_1 = arith.constant 1.000000e+00 : f32
    %0 = tensor.empty() : tensor<1024xf32>
    %1 = linalg.fill ins(%cst_1 : f32) outs(%0 : tensor<1024xf32>) -> tensor<1024xf32>
    %2 = linalg.fill ins(%cst_0 : f32) outs(%0 : tensor<1024xf32>) -> tensor<1024xf32>
    %3 = linalg.fill ins(%cst : f32) outs(%0 : tensor<1024xf32>) -> tensor<1024xf32>
    %4 = arith.extsi %arg7 : i32 to i64
    %5 = arith.muli %4, %c2048_i64 : i64
    %6 = arith.index_cast %5 : i64 to index
    %7 = arith.muli %4, %c4096_i64 : i64
    %8 = arith.index_cast %7 : i64 to index
    %9 = arith.muli %arg8, %c1024_i32 : i32
    %10 = arith.index_cast %9 : i32 to index
    %11 = arith.addi %8, %10 : index
    %12 = tts.make_tptr %arg2 to sizes: [1024], strides: [1], offsets: [%11], shape: [0], order: [] : <f16> to tensor<1024x!tt.ptr<f16>>
    %13 = arith.addi %10, %c1024 : index
    %14 = arith.minsi %13, %c2048 : index
    %15 = arith.maxsi %14, %10 : index
    %16 = arith.subi %15, %10 : index
    %17 = "tts.load"(%12, %16) <{operandSegmentSizes = array<i32: 1, 1, 0>, static_mask_dims = array<i64: -9223372036854775808>}> : (tensor<1024x!tt.ptr<f16>>, index) -> tensor<1024xf16>
    %18 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel"]} ins(%17 : tensor<1024xf16>) outs(%0 : tensor<1024xf32>) {
    ^bb0(%in: f16, %out: f32):
      %36 = arith.extf %in : f16 to f32
      linalg.yield %36 : f32
    } -> tensor<1024xf32>
    %19 = arith.addi %11, %c2048 : index
    %20 = tts.make_tptr %arg2 to sizes: [1024], strides: [1], offsets: [%19], shape: [0], order: [] : <f16> to tensor<1024x!tt.ptr<f16>>
    %21 = "tts.load"(%20, %16) <{operandSegmentSizes = array<i32: 1, 1, 0>, static_mask_dims = array<i64: -9223372036854775808>}> : (tensor<1024x!tt.ptr<f16>>, index) -> tensor<1024xf16>
    %22 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel"]} ins(%21 : tensor<1024xf16>) outs(%0 : tensor<1024xf32>) {
    ^bb0(%in: f16, %out: f32):
      %36 = arith.extf %in : f16 to f32
      linalg.yield %36 : f32
    } -> tensor<1024xf32>
    %23 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel"]} ins(%18 : tensor<1024xf32>) outs(%18 : tensor<1024xf32>) {
    ^bb0(%in: f32, %out: f32):
      %36 = arith.negf %in : f32
      linalg.yield %36 : f32
    } -> tensor<1024xf32>
    %24 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel"]} ins(%23 : tensor<1024xf32>) outs(%23 : tensor<1024xf32>) {
    ^bb0(%in: f32, %out: f32):
      %36 = math.exp %in : f32
      linalg.yield %36 : f32
    } -> tensor<1024xf32>
    %25 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%24, %1 : tensor<1024xf32>, tensor<1024xf32>) outs(%24 : tensor<1024xf32>) {
    ^bb0(%in: f32, %in_2: f32, %out: f32):
      %36 = arith.addf %in, %in_2 : f32
      linalg.yield %36 : f32
    } -> tensor<1024xf32>
    %26 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%1, %25 : tensor<1024xf32>, tensor<1024xf32>) outs(%1 : tensor<1024xf32>) {
    ^bb0(%in: f32, %in_2: f32, %out: f32):
      %36 = arith.divf %in, %in_2 : f32
      linalg.yield %36 : f32
    } -> tensor<1024xf32>
    %27 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%26, %18 : tensor<1024xf32>, tensor<1024xf32>) outs(%26 : tensor<1024xf32>) {
    ^bb0(%in: f32, %in_2: f32, %out: f32):
      %36 = arith.mulf %in, %in_2 : f32
      linalg.yield %36 : f32
    } -> tensor<1024xf32>
    %28 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%27, %3 : tensor<1024xf32>, tensor<1024xf32>) outs(%27 : tensor<1024xf32>) {
    ^bb0(%in: f32, %in_2: f32, %out: f32):
      %36 = arith.minnumf %in, %in_2 : f32
      linalg.yield %36 : f32
    } -> tensor<1024xf32>
    %29 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%22, %2 : tensor<1024xf32>, tensor<1024xf32>) outs(%22 : tensor<1024xf32>) {
    ^bb0(%in: f32, %in_2: f32, %out: f32):
      %36 = arith.maxnumf %in, %in_2 : f32
      linalg.yield %36 : f32
    } -> tensor<1024xf32>
    %30 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%29, %3 : tensor<1024xf32>, tensor<1024xf32>) outs(%29 : tensor<1024xf32>) {
    ^bb0(%in: f32, %in_2: f32, %out: f32):
      %36 = arith.minnumf %in, %in_2 : f32
      linalg.yield %36 : f32
    } -> tensor<1024xf32>
    %31 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%28, %30 : tensor<1024xf32>, tensor<1024xf32>) outs(%28 : tensor<1024xf32>) {
    ^bb0(%in: f32, %in_2: f32, %out: f32):
      %36 = arith.mulf %in, %in_2 : f32
      linalg.yield %36 : f32
    } -> tensor<1024xf32>
    %32 = tensor.empty() : tensor<1024xf16>
    %33 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel"]} ins(%31 : tensor<1024xf32>) outs(%32 : tensor<1024xf16>) {
    ^bb0(%in: f32, %out: f16):
      %36 = arith.truncf %in : f32 to f16
      linalg.yield %36 : f16
    } -> tensor<1024xf16>
    %34 = arith.addi %6, %10 : index
    %35 = tts.make_tptr %arg0 to sizes: [1024], strides: [1], offsets: [%34], shape: [0], order: [] : <f16> to tensor<1024x!tt.ptr<f16>>
    "tts.store"(%35, %33, %16) <{static_mask_dims = array<i64: -9223372036854775808>}> : (tensor<1024x!tt.ptr<f16>>, tensor<1024xf16>, index) -> ()
    return
  }
}

