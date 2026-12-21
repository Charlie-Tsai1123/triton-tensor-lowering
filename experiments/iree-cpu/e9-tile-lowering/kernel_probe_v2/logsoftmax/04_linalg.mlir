#map = affine_map<(d0) -> (d0)>
module {
  tt.func public @_log_softmax_kernel(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 64, 2048>, tts.parent_shape = array<i64: 131072>, tts.parent_strides = array<i64: 1>}, %arg1: !tt.ptr<f32> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 64, 2048>, tts.parent_shape = array<i64: 131072>, tts.parent_strides = array<i64: 1>}, %arg2: i32 {tt.divisibility = 16 : i32}, %arg3: i32 {tt.divisibility = 16 : i32}, %arg4: i32 {tt.divisibility = 16 : i32}) attributes {noinline = false, tts.assume_disjoint_args, tts.grid = array<i64: 64, 1, 1>} {
    %cst = arith.constant 0xFF800000 : f32
    %cst_0 = arith.constant 0.000000e+00 : f32
    %c1024_i32 = arith.constant 1024 : i32
    %c2048_i64 = arith.constant 2048 : i64
    %c0_i32 = arith.constant 0 : i32
    %c2048 = arith.constant 2048 : index
    %c1024 = arith.constant 1024 : index
    %c2048_i32 = arith.constant 2048 : i32
    %0 = tensor.empty() : tensor<1024xi32>
    %1 = linalg.fill ins(%c2048_i32 : i32) outs(%0 : tensor<1024xi32>) -> tensor<1024xi32>
    %2 = tensor.empty() : tensor<1024xf32>
    %3 = linalg.fill ins(%cst_0 : f32) outs(%2 : tensor<1024xf32>) -> tensor<1024xf32>
    %4 = tt.get_program_id x : i32
    %5 = arith.extsi %4 : i32 to i64
    %6 = arith.muli %5, %c2048_i64 : i64
    %7 = arith.index_cast %6 : i64 to index
    %8 = scf.for %arg5 = %c0_i32 to %c2048_i32 step %c1024_i32 iter_args(%arg6 = %cst) -> (f32)  : i32 {
      %17 = arith.index_cast %arg5 : i32 to index
      %18 = arith.addi %7, %17 : index
      %19 = tts.make_tptr %arg0 to sizes: [1024], strides: [1], offsets: [%18], shape: [0], order: [] : <f32> to tensor<1024x!tt.ptr<f32>>
      %20 = arith.addi %17, %c1024 : index
      %21 = arith.minsi %20, %c2048 : index
      %22 = arith.maxsi %21, %17 : index
      %23 = arith.subi %22, %17 : index
      %24 = "tts.load"(%19, %23, %cst) <{operandSegmentSizes = array<i32: 1, 1, 1>, static_mask_dims = array<i64: -9223372036854775808>}> : (tensor<1024x!tt.ptr<f32>>, index, f32) -> tensor<1024xf32>
      %25 = tensor.empty() : tensor<1024xf32>
      %26 = linalg.fill ins(%arg6 : f32) outs(%25 : tensor<1024xf32>) -> tensor<1024xf32>
      %27 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%24, %26 : tensor<1024xf32>, tensor<1024xf32>) outs(%24 : tensor<1024xf32>) {
      ^bb0(%in: f32, %in_1: f32, %out: f32):
        %29 = arith.maxnumf %in, %in_1 : f32
        linalg.yield %29 : f32
      } -> tensor<1024xf32>
      %28 = bufferization.alloc_tensor() : tensor<f32>
      %inserted = tensor.insert %cst into %28[] : tensor<f32>
      %reduced = linalg.reduce ins(%27 : tensor<1024xf32>) outs(%inserted : tensor<f32>) dimensions = [0] 
        (%in: f32, %init: f32) {
          %29 = arith.maxnumf %in, %init : f32
          linalg.yield %29 : f32
        }
      %extracted = tensor.extract %reduced[] : tensor<f32>
      scf.yield %extracted : f32
    }
    %9 = tensor.empty() : tensor<1024xi32>
    %10 = linalg.generic {indexing_maps = [#map], iterator_types = ["parallel"]} outs(%9 : tensor<1024xi32>) {
    ^bb0(%out: i32):
      %17 = linalg.index 0 : index
      %18 = arith.index_cast %17 : index to i32
      linalg.yield %18 : i32
    } -> tensor<1024xi32>
    %11 = tensor.empty() : tensor<1024xf32>
    %12 = linalg.fill ins(%8 : f32) outs(%11 : tensor<1024xf32>) -> tensor<1024xf32>
    %13 = scf.for %arg5 = %c0_i32 to %c2048_i32 step %c1024_i32 iter_args(%arg6 = %cst_0) -> (f32)  : i32 {
      %17 = tensor.empty() : tensor<1024xi32>
      %18 = linalg.fill ins(%arg5 : i32) outs(%17 : tensor<1024xi32>) -> tensor<1024xi32>
      %19 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%18, %10 : tensor<1024xi32>, tensor<1024xi32>) outs(%18 : tensor<1024xi32>) {
      ^bb0(%in: i32, %in_1: i32, %out: i32):
        %35 = arith.addi %in, %in_1 : i32
        linalg.yield %35 : i32
      } -> tensor<1024xi32>
      %20 = tensor.empty() : tensor<1024xi1>
      %21 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%19, %1 : tensor<1024xi32>, tensor<1024xi32>) outs(%20 : tensor<1024xi1>) {
      ^bb0(%in: i32, %in_1: i32, %out: i1):
        %35 = arith.cmpi slt, %in, %in_1 : i32
        linalg.yield %35 : i1
      } -> tensor<1024xi1>
      %22 = arith.index_cast %arg5 : i32 to index
      %23 = arith.addi %7, %22 : index
      %24 = tts.make_tptr %arg0 to sizes: [1024], strides: [1], offsets: [%23], shape: [0], order: [] : <f32> to tensor<1024x!tt.ptr<f32>>
      %25 = arith.addi %22, %c1024 : index
      %26 = arith.minsi %25, %c2048 : index
      %27 = arith.maxsi %26, %22 : index
      %28 = arith.subi %27, %22 : index
      %29 = "tts.load"(%24, %28, %cst_0) <{operandSegmentSizes = array<i32: 1, 1, 1>, static_mask_dims = array<i64: -9223372036854775808>}> : (tensor<1024x!tt.ptr<f32>>, index, f32) -> tensor<1024xf32>
      %30 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%29, %12 : tensor<1024xf32>, tensor<1024xf32>) outs(%29 : tensor<1024xf32>) {
      ^bb0(%in: f32, %in_1: f32, %out: f32):
        %35 = arith.subf %in, %in_1 : f32
        linalg.yield %35 : f32
      } -> tensor<1024xf32>
      %31 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel"]} ins(%30 : tensor<1024xf32>) outs(%30 : tensor<1024xf32>) {
      ^bb0(%in: f32, %out: f32):
        %35 = math.exp %in : f32
        linalg.yield %35 : f32
      } -> tensor<1024xf32>
      %32 = linalg.generic {indexing_maps = [#map, #map, #map, #map], iterator_types = ["parallel"]} ins(%21, %31, %3 : tensor<1024xi1>, tensor<1024xf32>, tensor<1024xf32>) outs(%31 : tensor<1024xf32>) {
      ^bb0(%in: i1, %in_1: f32, %in_2: f32, %out: f32):
        %35 = arith.select %in, %in_1, %in_2 : f32
        linalg.yield %35 : f32
      } -> tensor<1024xf32>
      %33 = bufferization.alloc_tensor() : tensor<f32>
      %inserted = tensor.insert %cst_0 into %33[] : tensor<f32>
      %reduced = linalg.reduce ins(%32 : tensor<1024xf32>) outs(%inserted : tensor<f32>) dimensions = [0] 
        (%in: f32, %init: f32) {
          %35 = arith.addf %in, %init : f32
          linalg.yield %35 : f32
        }
      %extracted = tensor.extract %reduced[] : tensor<f32>
      %34 = arith.addf %arg6, %extracted : f32
      scf.yield %34 : f32
    }
    %14 = math.log %13 : f32
    %15 = tensor.empty() : tensor<1024xf32>
    %16 = linalg.fill ins(%14 : f32) outs(%15 : tensor<1024xf32>) -> tensor<1024xf32>
    scf.for %arg5 = %c0_i32 to %c2048_i32 step %c1024_i32  : i32 {
      %17 = arith.index_cast %arg5 : i32 to index
      %18 = arith.addi %7, %17 : index
      %19 = tts.make_tptr %arg0 to sizes: [1024], strides: [1], offsets: [%18], shape: [0], order: [] : <f32> to tensor<1024x!tt.ptr<f32>>
      %20 = arith.addi %17, %c1024 : index
      %21 = arith.minsi %20, %c2048 : index
      %22 = arith.maxsi %21, %17 : index
      %23 = arith.subi %22, %17 : index
      %24 = "tts.load"(%19, %23) <{operandSegmentSizes = array<i32: 1, 1, 0>, static_mask_dims = array<i64: -9223372036854775808>}> : (tensor<1024x!tt.ptr<f32>>, index) -> tensor<1024xf32>
      %25 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%24, %12 : tensor<1024xf32>, tensor<1024xf32>) outs(%24 : tensor<1024xf32>) {
      ^bb0(%in: f32, %in_1: f32, %out: f32):
        %28 = arith.subf %in, %in_1 : f32
        linalg.yield %28 : f32
      } -> tensor<1024xf32>
      %26 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%25, %16 : tensor<1024xf32>, tensor<1024xf32>) outs(%25 : tensor<1024xf32>) {
      ^bb0(%in: f32, %in_1: f32, %out: f32):
        %28 = arith.subf %in, %in_1 : f32
        linalg.yield %28 : f32
      } -> tensor<1024xf32>
      %27 = tts.make_tptr %arg1 to sizes: [1024], strides: [1], offsets: [%18], shape: [0], order: [] : <f32> to tensor<1024x!tt.ptr<f32>>
      "tts.store"(%27, %26, %23) <{static_mask_dims = array<i64: -9223372036854775808>}> : (tensor<1024x!tt.ptr<f32>>, tensor<1024xf32>, index) -> ()
    }
    tt.return
  }
}

