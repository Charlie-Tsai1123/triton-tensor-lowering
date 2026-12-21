#map = affine_map<(d0) -> (d0)>
#map1 = affine_map<(d0, d1) -> (d0, d1)>
#map2 = affine_map<(d0, d1) -> (d0, 0)>
#map3 = affine_map<(d0, d1) -> (0, d1)>
module {
  tt.func public @scaled_mm_kernel(%arg0: !tt.ptr<i8> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 1024, 1024>, tts.parent_shape = array<i64: 1048576>, tts.parent_strides = array<i64: 1>}, %arg1: !tt.ptr<i8> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 1024, 1024>, tts.parent_shape = array<i64: 1048576>, tts.parent_strides = array<i64: 1>}, %arg2: !tt.ptr<f32> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 1024>, tts.parent_shape = array<i64: 1024>, tts.parent_strides = array<i64: 1>}, %arg3: !tt.ptr<f32> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 1024>, tts.parent_shape = array<i64: 1024>, tts.parent_strides = array<i64: 1>}, %arg4: !tt.ptr<f32> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 1024, 1024>, tts.parent_shape = array<i64: 1048576>, tts.parent_strides = array<i64: 1>}, %arg5: !tt.ptr<f32> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 1024>, tts.parent_shape = array<i64: 1024>, tts.parent_strides = array<i64: 1>}, %arg6: i32 {tt.divisibility = 16 : i32}, %arg7: i32 {tt.divisibility = 16 : i32}, %arg8: i32 {tt.divisibility = 16 : i32}, %arg9: i32 {tt.divisibility = 16 : i32}, %arg10: i32 {tt.divisibility = 16 : i32}, %arg11: i32 {tt.divisibility = 16 : i32}) attributes {noinline = false, tts.assume_disjoint_args, tts.grid = array<i64: 256, 1, 1>} {
    %c0 = arith.constant 0 : index
    %c1_i32 = arith.constant 1 : i32
    %c0_i64 = arith.constant 0 : i64
    %c0_i32 = arith.constant 0 : i32
    %c32768 = arith.constant 32768 : index
    %c128 = arith.constant 128 : index
    %c32 = arith.constant 32 : index
    %c1024 = arith.constant 1024 : index
    %c1 = arith.constant 1 : index
    %c8_i32 = arith.constant 8 : i32
    %c32_i32 = arith.constant 32 : i32
    %c128_i32 = arith.constant 128 : i32
    %0 = tensor.empty() : tensor<32xi32>
    %1 = linalg.fill ins(%c32_i32 : i32) outs(%0 : tensor<32xi32>) -> tensor<32xi32>
    %2 = tensor.empty() : tensor<32x128xi32>
    %3 = linalg.fill ins(%c0_i32 : i32) outs(%2 : tensor<32x128xi32>) -> tensor<32x128xi32>
    %4 = tt.get_program_id x : i32
    %5 = arith.divsi %4, %c8_i32 : i32
    %6 = arith.remsi %4, %c8_i32 : i32
    %7 = arith.muli %5, %c32_i32 : i32
    %8 = arith.index_cast %7 : i32 to index
    %9 = linalg.generic {indexing_maps = [#map], iterator_types = ["parallel"]} outs(%0 : tensor<32xi32>) {
    ^bb0(%out: i32):
      %39 = linalg.index 0 : index
      %40 = arith.index_cast %39 : index to i32
      linalg.yield %40 : i32
    } -> tensor<32xi32>
    %10 = arith.muli %6, %c128_i32 : i32
    %11 = arith.index_cast %10 : i32 to index
    %12 = arith.muli %8, %c1024 : index
    %13 = tts.make_tptr %arg2 to sizes: [32], strides: [1], offsets: [%8], shape: [0], order: [] : <f32> to tensor<32x!tt.ptr<f32>>
    %14 = tts.make_tptr %arg3 to sizes: [128], strides: [1], offsets: [%11], shape: [0], order: [] : <f32> to tensor<128x!tt.ptr<f32>>
    %15:5 = scf.for %arg12 = %c0_i32 to %c32_i32 step %c1_i32 iter_args(%arg13 = %3, %arg14 = %9, %arg15 = %c0, %arg16 = %12, %arg17 = %c0) -> (tensor<32x128xi32>, tensor<32xi32>, index, index, index)  : i32 {
      %39 = tts.make_tptr %arg1 to sizes: [32, 128], strides: [%c1024, %c1], offsets: [%arg17, %11], shape: [0, 0], order: [] : <i8> to tensor<32x128x!tt.ptr<i8>>
      %40 = tts.make_tptr %arg0 to sizes: [32, 32], strides: [%c1024, %c1], offsets: [%arg16, %c0], shape: [0, 0], order: [] : <i8> to tensor<32x32x!tt.ptr<i8>>
      %41 = arith.addi %8, %c32 : index
      %42 = arith.minsi %41, %c1024 : index
      %43 = arith.maxsi %42, %8 : index
      %44 = arith.subi %43, %8 : index
      %45 = arith.addi %arg15, %c32 : index
      %46 = arith.minsi %45, %c1024 : index
      %47 = arith.maxsi %46, %arg15 : index
      %48 = arith.subi %47, %arg15 : index
      %49 = arith.minsi %44, %c32 : index
      %50 = arith.minsi %48, %c32 : index
      %51 = "tts.load"(%40, %49, %50) <{operandSegmentSizes = array<i32: 1, 2, 0>, static_mask_dims = array<i64: -9223372036854775808, -9223372036854775808>}> : (tensor<32x32x!tt.ptr<i8>>, index, index) -> tensor<32x32xi8>
      %52 = arith.addi %11, %c128 : index
      %53 = arith.minsi %52, %c1024 : index
      %54 = arith.maxsi %53, %11 : index
      %55 = arith.subi %54, %11 : index
      %56 = arith.minsi %55, %c128 : index
      %57 = "tts.load"(%39, %50, %56) <{operandSegmentSizes = array<i32: 1, 2, 0>, static_mask_dims = array<i64: -9223372036854775808, -9223372036854775808>}> : (tensor<32x128x!tt.ptr<i8>>, index, index) -> tensor<32x128xi8>
      %58 = linalg.matmul ins(%51, %57 : tensor<32x32xi8>, tensor<32x128xi8>) outs(%3 : tensor<32x128xi32>) -> tensor<32x128xi32>
      %59 = linalg.generic {indexing_maps = [#map1, #map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%arg13, %58 : tensor<32x128xi32>, tensor<32x128xi32>) outs(%arg13 : tensor<32x128xi32>) {
      ^bb0(%in: i32, %in_1: i32, %out: i32):
        %63 = arith.addi %in, %in_1 : i32
        linalg.yield %63 : i32
      } -> tensor<32x128xi32>
      %60 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%arg14, %1 : tensor<32xi32>, tensor<32xi32>) outs(%arg14 : tensor<32xi32>) {
      ^bb0(%in: i32, %in_1: i32, %out: i32):
        %63 = arith.addi %in, %in_1 : i32
        linalg.yield %63 : i32
      } -> tensor<32xi32>
      %61 = arith.addi %arg16, %c32 : index
      %62 = arith.addi %arg17, %c32768 : index
      scf.yield %59, %60, %45, %61, %62 : tensor<32x128xi32>, tensor<32xi32>, index, index, index
    }
    %16 = arith.addi %8, %c32 : index
    %17 = arith.minsi %16, %c1024 : index
    %18 = arith.maxsi %17, %8 : index
    %19 = arith.subi %18, %8 : index
    %20 = "tts.load"(%13, %19) <{operandSegmentSizes = array<i32: 1, 1, 0>, static_mask_dims = array<i64: -9223372036854775808>}> : (tensor<32x!tt.ptr<f32>>, index) -> tensor<32xf32>
    %expanded = tensor.expand_shape %20 [[0, 1]] output_shape [32, 1] : tensor<32xf32> into tensor<32x1xf32>
    %21 = tensor.empty() : tensor<32x128xf32>
    %22 = linalg.generic {indexing_maps = [#map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%15#0 : tensor<32x128xi32>) outs(%21 : tensor<32x128xf32>) {
    ^bb0(%in: i32, %out: f32):
      %39 = arith.sitofp %in : i32 to f32
      linalg.yield %39 : f32
    } -> tensor<32x128xf32>
    %23 = linalg.generic {indexing_maps = [#map2, #map1], iterator_types = ["parallel", "parallel"]} ins(%expanded : tensor<32x1xf32>) outs(%21 : tensor<32x128xf32>) attrs =  {broadcastDims = array<i64: 1>} {
    ^bb0(%in: f32, %out: f32):
      linalg.yield %in : f32
    } -> tensor<32x128xf32>
    %24 = linalg.generic {indexing_maps = [#map1, #map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%23, %22 : tensor<32x128xf32>, tensor<32x128xf32>) outs(%23 : tensor<32x128xf32>) {
    ^bb0(%in: f32, %in_1: f32, %out: f32):
      %39 = arith.mulf %in, %in_1 : f32
      linalg.yield %39 : f32
    } -> tensor<32x128xf32>
    %25 = arith.addi %11, %c128 : index
    %26 = arith.minsi %25, %c1024 : index
    %27 = arith.maxsi %26, %11 : index
    %28 = arith.subi %27, %11 : index
    %29 = "tts.load"(%14, %28) <{operandSegmentSizes = array<i32: 1, 1, 0>, static_mask_dims = array<i64: -9223372036854775808>}> : (tensor<128x!tt.ptr<f32>>, index) -> tensor<128xf32>
    %expanded_0 = tensor.expand_shape %29 [[0, 1]] output_shape [128, 1] : tensor<128xf32> into tensor<128x1xf32>
    %30 = tensor.empty() : tensor<1x128xf32>
    %transposed = linalg.transpose ins(%expanded_0 : tensor<128x1xf32>) outs(%30 : tensor<1x128xf32>) permutation = [1, 0] 
    %31 = linalg.generic {indexing_maps = [#map3, #map1], iterator_types = ["parallel", "parallel"]} ins(%transposed : tensor<1x128xf32>) outs(%21 : tensor<32x128xf32>) attrs =  {broadcastDims = array<i64: 0>} {
    ^bb0(%in: f32, %out: f32):
      linalg.yield %in : f32
    } -> tensor<32x128xf32>
    %32 = linalg.generic {indexing_maps = [#map1, #map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%31, %24 : tensor<32x128xf32>, tensor<32x128xf32>) outs(%31 : tensor<32x128xf32>) {
    ^bb0(%in: f32, %in_1: f32, %out: f32):
      %39 = arith.mulf %in, %in_1 : f32
      linalg.yield %39 : f32
    } -> tensor<32x128xf32>
    %33 = tt.ptr_to_int %arg5 : !tt.ptr<f32> -> i64
    %34 = arith.cmpi ne, %33, %c0_i64 : i64
    %35 = scf.if %34 -> (tensor<32x128xf32>) {
      %39 = tts.make_tptr %arg5 to sizes: [128], strides: [1], offsets: [%11], shape: [0], order: [] : <f32> to tensor<128x!tt.ptr<f32>>
      %40 = "tts.load"(%39, %28) <{operandSegmentSizes = array<i32: 1, 1, 0>, static_mask_dims = array<i64: -9223372036854775808>}> : (tensor<128x!tt.ptr<f32>>, index) -> tensor<128xf32>
      %expanded_1 = tensor.expand_shape %40 [[0, 1]] output_shape [1, 128] : tensor<128xf32> into tensor<1x128xf32>
      %41 = linalg.generic {indexing_maps = [#map3, #map1], iterator_types = ["parallel", "parallel"]} ins(%expanded_1 : tensor<1x128xf32>) outs(%21 : tensor<32x128xf32>) attrs =  {broadcastDims = array<i64: 0>} {
      ^bb0(%in: f32, %out: f32):
        linalg.yield %in : f32
      } -> tensor<32x128xf32>
      %42 = linalg.generic {indexing_maps = [#map1, #map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%32, %41 : tensor<32x128xf32>, tensor<32x128xf32>) outs(%32 : tensor<32x128xf32>) {
      ^bb0(%in: f32, %in_2: f32, %out: f32):
        %43 = arith.addf %in, %in_2 : f32
        linalg.yield %43 : f32
      } -> tensor<32x128xf32>
      scf.yield %42 : tensor<32x128xf32>
    } else {
      scf.yield %32 : tensor<32x128xf32>
    }
    %36 = tts.make_tptr %arg4 to sizes: [32, 128], strides: [%c1024, 1], offsets: [%12, %11], shape: [0, 0], order: [] : <f32> to tensor<32x128x!tt.ptr<f32>>
    %37 = arith.minsi %19, %c32 : index
    %38 = arith.minsi %28, %c128 : index
    "tts.store"(%36, %35, %37, %38) <{static_mask_dims = array<i64: -9223372036854775808, -9223372036854775808>}> : (tensor<32x128x!tt.ptr<f32>>, tensor<32x128xf32>, index, index) -> ()
    tt.return
  }
}

