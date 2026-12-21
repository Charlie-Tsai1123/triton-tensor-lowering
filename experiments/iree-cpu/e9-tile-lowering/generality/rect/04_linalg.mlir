#map = affine_map<(d0) -> (d0)>
#map1 = affine_map<(d0, d1) -> (d0, d1)>
#map2 = affine_map<(d0, d1) -> (d0, 0)>
#map3 = affine_map<(d0, d1) -> (0, d1)>
module {
  tt.func public @scaled_mm_kernel(%arg0: !tt.ptr<i8> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 512, 1024>, tts.parent_shape = array<i64: 524288>, tts.parent_strides = array<i64: 1>}, %arg1: !tt.ptr<i8> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 1024, 2048>, tts.parent_shape = array<i64: 2097152>, tts.parent_strides = array<i64: 1>}, %arg2: !tt.ptr<f32> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 512>, tts.parent_shape = array<i64: 512>, tts.parent_strides = array<i64: 1>}, %arg3: !tt.ptr<f32> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 2048>, tts.parent_shape = array<i64: 2048>, tts.parent_strides = array<i64: 1>}, %arg4: !tt.ptr<f32> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 512, 2048>, tts.parent_shape = array<i64: 1048576>, tts.parent_strides = array<i64: 1>}, %arg5: !tt.ptr<f32> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 2048>, tts.parent_shape = array<i64: 2048>, tts.parent_strides = array<i64: 1>}, %arg6: i32 {tt.divisibility = 16 : i32}, %arg7: i32 {tt.divisibility = 16 : i32}, %arg8: i32 {tt.divisibility = 16 : i32}, %arg9: i32 {tt.divisibility = 16 : i32}, %arg10: i32 {tt.divisibility = 16 : i32}, %arg11: i32 {tt.divisibility = 16 : i32}) attributes {noinline = false, tts.assume_disjoint_args, tts.grid = array<i64: 256, 1, 1>} {
    %c0 = arith.constant 0 : index
    %c1_i32 = arith.constant 1 : i32
    %c0_i64 = arith.constant 0 : i64
    %c0_i32 = arith.constant 0 : i32
    %c65536 = arith.constant 65536 : index
    %c128 = arith.constant 128 : index
    %c512 = arith.constant 512 : index
    %c32 = arith.constant 32 : index
    %c2048 = arith.constant 2048 : index
    %c1024 = arith.constant 1024 : index
    %c1 = arith.constant 1 : index
    %c16_i32 = arith.constant 16 : i32
    %c32_i32 = arith.constant 32 : i32
    %c128_i32 = arith.constant 128 : i32
    %0 = tensor.empty() : tensor<32xi32>
    %1 = linalg.fill ins(%c32_i32 : i32) outs(%0 : tensor<32xi32>) -> tensor<32xi32>
    %2 = tensor.empty() : tensor<32x128xi32>
    %3 = linalg.fill ins(%c0_i32 : i32) outs(%2 : tensor<32x128xi32>) -> tensor<32x128xi32>
    %4 = tt.get_program_id x : i32
    %5 = arith.divsi %4, %c16_i32 : i32
    %6 = arith.remsi %4, %c16_i32 : i32
    %7 = arith.muli %5, %c32_i32 : i32
    %8 = arith.index_cast %7 : i32 to index
    %9 = tensor.empty() : tensor<32xi32>
    %10 = linalg.generic {indexing_maps = [#map], iterator_types = ["parallel"]} outs(%9 : tensor<32xi32>) {
    ^bb0(%out: i32):
      %43 = linalg.index 0 : index
      %44 = arith.index_cast %43 : index to i32
      linalg.yield %44 : i32
    } -> tensor<32xi32>
    %11 = arith.muli %6, %c128_i32 : i32
    %12 = arith.index_cast %11 : i32 to index
    %13 = arith.muli %8, %c1024 : index
    %14 = tts.make_tptr %arg2 to sizes: [32], strides: [1], offsets: [%8], shape: [0], order: [] : <f32> to tensor<32x!tt.ptr<f32>>
    %15 = tts.make_tptr %arg3 to sizes: [128], strides: [1], offsets: [%12], shape: [0], order: [] : <f32> to tensor<128x!tt.ptr<f32>>
    %16:5 = scf.for %arg12 = %c0_i32 to %c32_i32 step %c1_i32 iter_args(%arg13 = %3, %arg14 = %10, %arg15 = %c0, %arg16 = %13, %arg17 = %c0) -> (tensor<32x128xi32>, tensor<32xi32>, index, index, index)  : i32 {
      %43 = tts.make_tptr %arg1 to sizes: [32, 128], strides: [%c2048, %c1], offsets: [%arg17, %12], shape: [0, 0], order: [] : <i8> to tensor<32x128x!tt.ptr<i8>>
      %44 = tts.make_tptr %arg0 to sizes: [32, 32], strides: [%c1024, %c1], offsets: [%arg16, %c0], shape: [0, 0], order: [] : <i8> to tensor<32x32x!tt.ptr<i8>>
      %45 = arith.addi %8, %c32 : index
      %46 = arith.minsi %45, %c512 : index
      %47 = arith.maxsi %46, %8 : index
      %48 = arith.subi %47, %8 : index
      %49 = arith.addi %arg15, %c32 : index
      %50 = arith.minsi %49, %c1024 : index
      %51 = arith.maxsi %50, %arg15 : index
      %52 = arith.subi %51, %arg15 : index
      %53 = arith.minsi %48, %c32 : index
      %54 = arith.minsi %52, %c32 : index
      %55 = "tts.load"(%44, %53, %54) <{operandSegmentSizes = array<i32: 1, 2, 0>, static_mask_dims = array<i64: -9223372036854775808, -9223372036854775808>}> : (tensor<32x32x!tt.ptr<i8>>, index, index) -> tensor<32x32xi8>
      %56 = arith.addi %12, %c128 : index
      %57 = arith.minsi %56, %c2048 : index
      %58 = arith.maxsi %57, %12 : index
      %59 = arith.subi %58, %12 : index
      %60 = arith.minsi %59, %c128 : index
      %61 = "tts.load"(%43, %54, %60) <{operandSegmentSizes = array<i32: 1, 2, 0>, static_mask_dims = array<i64: -9223372036854775808, -9223372036854775808>}> : (tensor<32x128x!tt.ptr<i8>>, index, index) -> tensor<32x128xi8>
      %62 = tensor.empty() : tensor<32x128xi32>
      %63 = linalg.fill ins(%c0_i32 : i32) outs(%62 : tensor<32x128xi32>) -> tensor<32x128xi32>
      %64 = linalg.matmul ins(%55, %61 : tensor<32x32xi8>, tensor<32x128xi8>) outs(%63 : tensor<32x128xi32>) -> tensor<32x128xi32>
      %65 = linalg.generic {indexing_maps = [#map1, #map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%arg13, %64 : tensor<32x128xi32>, tensor<32x128xi32>) outs(%arg13 : tensor<32x128xi32>) {
      ^bb0(%in: i32, %in_1: i32, %out: i32):
        %69 = arith.addi %in, %in_1 : i32
        linalg.yield %69 : i32
      } -> tensor<32x128xi32>
      %66 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%arg14, %1 : tensor<32xi32>, tensor<32xi32>) outs(%arg14 : tensor<32xi32>) {
      ^bb0(%in: i32, %in_1: i32, %out: i32):
        %69 = arith.addi %in, %in_1 : i32
        linalg.yield %69 : i32
      } -> tensor<32xi32>
      %67 = arith.addi %arg16, %c32 : index
      %68 = arith.addi %arg17, %c65536 : index
      scf.yield %65, %66, %49, %67, %68 : tensor<32x128xi32>, tensor<32xi32>, index, index, index
    }
    %17 = arith.addi %8, %c32 : index
    %18 = arith.minsi %17, %c512 : index
    %19 = arith.maxsi %18, %8 : index
    %20 = arith.subi %19, %8 : index
    %21 = "tts.load"(%14, %20) <{operandSegmentSizes = array<i32: 1, 1, 0>, static_mask_dims = array<i64: -9223372036854775808>}> : (tensor<32x!tt.ptr<f32>>, index) -> tensor<32xf32>
    %expanded = tensor.expand_shape %21 [[0, 1]] output_shape [32, 1] : tensor<32xf32> into tensor<32x1xf32>
    %22 = tensor.empty() : tensor<32x128xf32>
    %23 = linalg.generic {indexing_maps = [#map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%16#0 : tensor<32x128xi32>) outs(%22 : tensor<32x128xf32>) {
    ^bb0(%in: i32, %out: f32):
      %43 = arith.sitofp %in : i32 to f32
      linalg.yield %43 : f32
    } -> tensor<32x128xf32>
    %24 = tensor.empty() : tensor<32x128xf32>
    %25 = linalg.generic {indexing_maps = [#map2, #map1], iterator_types = ["parallel", "parallel"]} ins(%expanded : tensor<32x1xf32>) outs(%24 : tensor<32x128xf32>) attrs =  {broadcastDims = array<i64: 1>} {
    ^bb0(%in: f32, %out: f32):
      linalg.yield %in : f32
    } -> tensor<32x128xf32>
    %26 = linalg.generic {indexing_maps = [#map1, #map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%25, %23 : tensor<32x128xf32>, tensor<32x128xf32>) outs(%25 : tensor<32x128xf32>) {
    ^bb0(%in: f32, %in_1: f32, %out: f32):
      %43 = arith.mulf %in, %in_1 : f32
      linalg.yield %43 : f32
    } -> tensor<32x128xf32>
    %27 = arith.addi %12, %c128 : index
    %28 = arith.minsi %27, %c2048 : index
    %29 = arith.maxsi %28, %12 : index
    %30 = arith.subi %29, %12 : index
    %31 = "tts.load"(%15, %30) <{operandSegmentSizes = array<i32: 1, 1, 0>, static_mask_dims = array<i64: -9223372036854775808>}> : (tensor<128x!tt.ptr<f32>>, index) -> tensor<128xf32>
    %expanded_0 = tensor.expand_shape %31 [[0, 1]] output_shape [128, 1] : tensor<128xf32> into tensor<128x1xf32>
    %32 = tensor.empty() : tensor<1x128xf32>
    %transposed = linalg.transpose ins(%expanded_0 : tensor<128x1xf32>) outs(%32 : tensor<1x128xf32>) permutation = [1, 0] 
    %33 = tensor.empty() : tensor<32x128xf32>
    %34 = linalg.generic {indexing_maps = [#map3, #map1], iterator_types = ["parallel", "parallel"]} ins(%transposed : tensor<1x128xf32>) outs(%33 : tensor<32x128xf32>) attrs =  {broadcastDims = array<i64: 0>} {
    ^bb0(%in: f32, %out: f32):
      linalg.yield %in : f32
    } -> tensor<32x128xf32>
    %35 = linalg.generic {indexing_maps = [#map1, #map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%34, %26 : tensor<32x128xf32>, tensor<32x128xf32>) outs(%34 : tensor<32x128xf32>) {
    ^bb0(%in: f32, %in_1: f32, %out: f32):
      %43 = arith.mulf %in, %in_1 : f32
      linalg.yield %43 : f32
    } -> tensor<32x128xf32>
    %36 = tt.ptr_to_int %arg5 : !tt.ptr<f32> -> i64
    %37 = arith.cmpi ne, %36, %c0_i64 : i64
    %38 = scf.if %37 -> (tensor<32x128xf32>) {
      %43 = tts.make_tptr %arg5 to sizes: [128], strides: [1], offsets: [%12], shape: [0], order: [] : <f32> to tensor<128x!tt.ptr<f32>>
      %44 = "tts.load"(%43, %30) <{operandSegmentSizes = array<i32: 1, 1, 0>, static_mask_dims = array<i64: -9223372036854775808>}> : (tensor<128x!tt.ptr<f32>>, index) -> tensor<128xf32>
      %expanded_1 = tensor.expand_shape %44 [[0, 1]] output_shape [1, 128] : tensor<128xf32> into tensor<1x128xf32>
      %45 = tensor.empty() : tensor<32x128xf32>
      %46 = linalg.generic {indexing_maps = [#map3, #map1], iterator_types = ["parallel", "parallel"]} ins(%expanded_1 : tensor<1x128xf32>) outs(%45 : tensor<32x128xf32>) attrs =  {broadcastDims = array<i64: 0>} {
      ^bb0(%in: f32, %out: f32):
        linalg.yield %in : f32
      } -> tensor<32x128xf32>
      %47 = linalg.generic {indexing_maps = [#map1, #map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%35, %46 : tensor<32x128xf32>, tensor<32x128xf32>) outs(%35 : tensor<32x128xf32>) {
      ^bb0(%in: f32, %in_2: f32, %out: f32):
        %48 = arith.addf %in, %in_2 : f32
        linalg.yield %48 : f32
      } -> tensor<32x128xf32>
      scf.yield %47 : tensor<32x128xf32>
    } else {
      scf.yield %35 : tensor<32x128xf32>
    }
    %39 = arith.muli %8, %c2048 : index
    %40 = tts.make_tptr %arg4 to sizes: [32, 128], strides: [%c2048, 1], offsets: [%39, %12], shape: [0, 0], order: [] : <f32> to tensor<32x128x!tt.ptr<f32>>
    %41 = arith.minsi %20, %c32 : index
    %42 = arith.minsi %30, %c128 : index
    "tts.store"(%40, %38, %41, %42) <{static_mask_dims = array<i64: -9223372036854775808, -9223372036854775808>}> : (tensor<32x128x!tt.ptr<f32>>, tensor<32x128xf32>, index, index) -> ()
    tt.return
  }
}

