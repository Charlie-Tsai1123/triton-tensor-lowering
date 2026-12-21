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
    %2 = linalg.fill ins(%cst_0 : f32) outs(%0 : tensor<1024xf32>) -> tensor<1024xf32>
    %3 = linalg.fill ins(%cst : f32) outs(%0 : tensor<1024xf32>) -> tensor<1024xf32>
    %4 = tt.get_program_id x : i32
    %5 = arith.extsi %4 : i32 to i64
    %6 = tt.get_program_id y : i32
    %7 = arith.muli %5, %c2048_i64 : i64
    %8 = arith.index_cast %7 : i64 to index
    %9 = arith.muli %5, %c4096_i64 : i64
    %10 = arith.index_cast %9 : i64 to index
    %11 = arith.muli %6, %c1024_i32 : i32
    %12 = arith.index_cast %11 : i32 to index
    %13 = arith.addi %10, %12 : index
    %14 = tts.make_tptr %arg2 to sizes: [1024], strides: [1], offsets: [%13], shape: [0], order: [] : <f16> to tensor<1024x!tt.ptr<f16>>
    %15 = arith.addi %12, %c1024 : index
    %16 = arith.minsi %15, %c2048 : index
    %17 = arith.maxsi %16, %12 : index
    %18 = arith.subi %17, %12 : index
    %19 = "tts.load"(%14, %18) <{operandSegmentSizes = array<i32: 1, 1, 0>, static_mask_dims = array<i64: -9223372036854775808>}> : (tensor<1024x!tt.ptr<f16>>, index) -> tensor<1024xf16>
    %20 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel"]} ins(%19 : tensor<1024xf16>) outs(%0 : tensor<1024xf32>) {
    ^bb0(%in: f16, %out: f32):
      %38 = arith.extf %in : f16 to f32
      linalg.yield %38 : f32
    } -> tensor<1024xf32>
    %21 = arith.addi %13, %c2048 : index
    %22 = tts.make_tptr %arg2 to sizes: [1024], strides: [1], offsets: [%21], shape: [0], order: [] : <f16> to tensor<1024x!tt.ptr<f16>>
    %23 = "tts.load"(%22, %18) <{operandSegmentSizes = array<i32: 1, 1, 0>, static_mask_dims = array<i64: -9223372036854775808>}> : (tensor<1024x!tt.ptr<f16>>, index) -> tensor<1024xf16>
    %24 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel"]} ins(%23 : tensor<1024xf16>) outs(%0 : tensor<1024xf32>) {
    ^bb0(%in: f16, %out: f32):
      %38 = arith.extf %in : f16 to f32
      linalg.yield %38 : f32
    } -> tensor<1024xf32>
    %25 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel"]} ins(%20 : tensor<1024xf32>) outs(%20 : tensor<1024xf32>) {
    ^bb0(%in: f32, %out: f32):
      %38 = arith.negf %in : f32
      linalg.yield %38 : f32
    } -> tensor<1024xf32>
    %26 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel"]} ins(%25 : tensor<1024xf32>) outs(%25 : tensor<1024xf32>) {
    ^bb0(%in: f32, %out: f32):
      %38 = math.exp %in : f32
      linalg.yield %38 : f32
    } -> tensor<1024xf32>
    %27 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%26, %1 : tensor<1024xf32>, tensor<1024xf32>) outs(%26 : tensor<1024xf32>) {
    ^bb0(%in: f32, %in_2: f32, %out: f32):
      %38 = arith.addf %in, %in_2 : f32
      linalg.yield %38 : f32
    } -> tensor<1024xf32>
    %28 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%1, %27 : tensor<1024xf32>, tensor<1024xf32>) outs(%1 : tensor<1024xf32>) {
    ^bb0(%in: f32, %in_2: f32, %out: f32):
      %38 = arith.divf %in, %in_2 : f32
      linalg.yield %38 : f32
    } -> tensor<1024xf32>
    %29 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%28, %20 : tensor<1024xf32>, tensor<1024xf32>) outs(%28 : tensor<1024xf32>) {
    ^bb0(%in: f32, %in_2: f32, %out: f32):
      %38 = arith.mulf %in, %in_2 : f32
      linalg.yield %38 : f32
    } -> tensor<1024xf32>
    %30 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%29, %3 : tensor<1024xf32>, tensor<1024xf32>) outs(%29 : tensor<1024xf32>) {
    ^bb0(%in: f32, %in_2: f32, %out: f32):
      %38 = arith.minnumf %in, %in_2 : f32
      linalg.yield %38 : f32
    } -> tensor<1024xf32>
    %31 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%24, %2 : tensor<1024xf32>, tensor<1024xf32>) outs(%24 : tensor<1024xf32>) {
    ^bb0(%in: f32, %in_2: f32, %out: f32):
      %38 = arith.maxnumf %in, %in_2 : f32
      linalg.yield %38 : f32
    } -> tensor<1024xf32>
    %32 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%31, %3 : tensor<1024xf32>, tensor<1024xf32>) outs(%31 : tensor<1024xf32>) {
    ^bb0(%in: f32, %in_2: f32, %out: f32):
      %38 = arith.minnumf %in, %in_2 : f32
      linalg.yield %38 : f32
    } -> tensor<1024xf32>
    %33 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%30, %32 : tensor<1024xf32>, tensor<1024xf32>) outs(%30 : tensor<1024xf32>) {
    ^bb0(%in: f32, %in_2: f32, %out: f32):
      %38 = arith.mulf %in, %in_2 : f32
      linalg.yield %38 : f32
    } -> tensor<1024xf32>
    %34 = tensor.empty() : tensor<1024xf16>
    %35 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel"]} ins(%33 : tensor<1024xf32>) outs(%34 : tensor<1024xf16>) {
    ^bb0(%in: f32, %out: f16):
      %38 = arith.truncf %in : f32 to f16
      linalg.yield %38 : f16
    } -> tensor<1024xf16>
    %36 = arith.addi %8, %12 : index
    %37 = tts.make_tptr %arg0 to sizes: [1024], strides: [1], offsets: [%36], shape: [0], order: [] : <f16> to tensor<1024x!tt.ptr<f16>>
    "tts.store"(%37, %35, %18) <{static_mask_dims = array<i64: -9223372036854775808>}> : (tensor<1024x!tt.ptr<f16>>, tensor<1024xf16>, index) -> ()
    tt.return
  }
}

