#map = affine_map<(d0) -> (d0)>
module {
  tt.func public @_swiglustep_and_mul_kernel(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 16, 2048>, tts.parent_shape = array<i64: 32768>, tts.parent_strides = array<i64: 1>}, %arg1: i32 {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<f16> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 16, 4096>, tts.parent_shape = array<i64: 65536>, tts.parent_strides = array<i64: 1>}, %arg3: i32 {tt.divisibility = 16 : i32}) attributes {noinline = false, tts.assume_disjoint_args, tts.grid = array<i64: 16, 2, 1>} {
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
    %2 = tensor.empty() : tensor<1024xf32>
    %3 = linalg.fill ins(%cst_0 : f32) outs(%2 : tensor<1024xf32>) -> tensor<1024xf32>
    %4 = tensor.empty() : tensor<1024xf32>
    %5 = linalg.fill ins(%cst : f32) outs(%4 : tensor<1024xf32>) -> tensor<1024xf32>
    %6 = tt.get_program_id x : i32
    %7 = arith.extsi %6 : i32 to i64
    %8 = tt.get_program_id y : i32
    %9 = arith.muli %7, %c2048_i64 : i64
    %10 = arith.index_cast %9 : i64 to index
    %11 = arith.muli %7, %c4096_i64 : i64
    %12 = arith.index_cast %11 : i64 to index
    %13 = arith.muli %8, %c1024_i32 : i32
    %14 = arith.index_cast %13 : i32 to index
    %15 = arith.addi %12, %14 : index
    %16 = tts.make_tptr %arg2 to sizes: [1024], strides: [1], offsets: [%15], shape: [0], order: [] : <f16> to tensor<1024x!tt.ptr<f16>>
    %17 = arith.addi %14, %c1024 : index
    %18 = arith.minsi %17, %c2048 : index
    %19 = arith.maxsi %18, %14 : index
    %20 = arith.subi %19, %14 : index
    %21 = "tts.load"(%16, %20) <{operandSegmentSizes = array<i32: 1, 1, 0>, static_mask_dims = array<i64: -9223372036854775808>}> : (tensor<1024x!tt.ptr<f16>>, index) -> tensor<1024xf16>
    %22 = tensor.empty() : tensor<1024xf32>
    %23 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel"]} ins(%21 : tensor<1024xf16>) outs(%22 : tensor<1024xf32>) {
    ^bb0(%in: f16, %out: f32):
      %42 = arith.extf %in : f16 to f32
      linalg.yield %42 : f32
    } -> tensor<1024xf32>
    %24 = arith.addi %15, %c2048 : index
    %25 = tts.make_tptr %arg2 to sizes: [1024], strides: [1], offsets: [%24], shape: [0], order: [] : <f16> to tensor<1024x!tt.ptr<f16>>
    %26 = "tts.load"(%25, %20) <{operandSegmentSizes = array<i32: 1, 1, 0>, static_mask_dims = array<i64: -9223372036854775808>}> : (tensor<1024x!tt.ptr<f16>>, index) -> tensor<1024xf16>
    %27 = tensor.empty() : tensor<1024xf32>
    %28 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel"]} ins(%26 : tensor<1024xf16>) outs(%27 : tensor<1024xf32>) {
    ^bb0(%in: f16, %out: f32):
      %42 = arith.extf %in : f16 to f32
      linalg.yield %42 : f32
    } -> tensor<1024xf32>
    %29 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel"]} ins(%23 : tensor<1024xf32>) outs(%23 : tensor<1024xf32>) {
    ^bb0(%in: f32, %out: f32):
      %42 = arith.negf %in : f32
      linalg.yield %42 : f32
    } -> tensor<1024xf32>
    %30 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel"]} ins(%29 : tensor<1024xf32>) outs(%29 : tensor<1024xf32>) {
    ^bb0(%in: f32, %out: f32):
      %42 = math.exp %in : f32
      linalg.yield %42 : f32
    } -> tensor<1024xf32>
    %31 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%30, %1 : tensor<1024xf32>, tensor<1024xf32>) outs(%30 : tensor<1024xf32>) {
    ^bb0(%in: f32, %in_2: f32, %out: f32):
      %42 = arith.addf %in, %in_2 : f32
      linalg.yield %42 : f32
    } -> tensor<1024xf32>
    %32 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%1, %31 : tensor<1024xf32>, tensor<1024xf32>) outs(%1 : tensor<1024xf32>) {
    ^bb0(%in: f32, %in_2: f32, %out: f32):
      %42 = arith.divf %in, %in_2 : f32
      linalg.yield %42 : f32
    } -> tensor<1024xf32>
    %33 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%32, %23 : tensor<1024xf32>, tensor<1024xf32>) outs(%32 : tensor<1024xf32>) {
    ^bb0(%in: f32, %in_2: f32, %out: f32):
      %42 = arith.mulf %in, %in_2 : f32
      linalg.yield %42 : f32
    } -> tensor<1024xf32>
    %34 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%33, %5 : tensor<1024xf32>, tensor<1024xf32>) outs(%33 : tensor<1024xf32>) {
    ^bb0(%in: f32, %in_2: f32, %out: f32):
      %42 = arith.minnumf %in, %in_2 : f32
      linalg.yield %42 : f32
    } -> tensor<1024xf32>
    %35 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%28, %3 : tensor<1024xf32>, tensor<1024xf32>) outs(%28 : tensor<1024xf32>) {
    ^bb0(%in: f32, %in_2: f32, %out: f32):
      %42 = arith.maxnumf %in, %in_2 : f32
      linalg.yield %42 : f32
    } -> tensor<1024xf32>
    %36 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%35, %5 : tensor<1024xf32>, tensor<1024xf32>) outs(%35 : tensor<1024xf32>) {
    ^bb0(%in: f32, %in_2: f32, %out: f32):
      %42 = arith.minnumf %in, %in_2 : f32
      linalg.yield %42 : f32
    } -> tensor<1024xf32>
    %37 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%34, %36 : tensor<1024xf32>, tensor<1024xf32>) outs(%34 : tensor<1024xf32>) {
    ^bb0(%in: f32, %in_2: f32, %out: f32):
      %42 = arith.mulf %in, %in_2 : f32
      linalg.yield %42 : f32
    } -> tensor<1024xf32>
    %38 = tensor.empty() : tensor<1024xf16>
    %39 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel"]} ins(%37 : tensor<1024xf32>) outs(%38 : tensor<1024xf16>) {
    ^bb0(%in: f32, %out: f16):
      %42 = arith.truncf %in : f32 to f16
      linalg.yield %42 : f16
    } -> tensor<1024xf16>
    %40 = arith.addi %10, %14 : index
    %41 = tts.make_tptr %arg0 to sizes: [1024], strides: [1], offsets: [%40], shape: [0], order: [] : <f16> to tensor<1024x!tt.ptr<f16>>
    "tts.store"(%41, %39, %20) <{static_mask_dims = array<i64: -9223372036854775808>}> : (tensor<1024x!tt.ptr<f16>>, tensor<1024xf16>, index) -> ()
    tt.return
  }
}

