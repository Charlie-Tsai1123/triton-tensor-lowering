#map = affine_map<(d0, d1) -> (d0, d1)>
#map1 = affine_map<(d0, d1) -> (d0, 0)>
#map2 = affine_map<(d0, d1) -> (0, d1)>
module {
  func.func @scaled_mm_kernel(%arg0: memref<*xf32> {tt.divisibility = 16 : i32}, %arg1: memref<*xf32> {tt.divisibility = 16 : i32}, %arg2: memref<*xf32> {tt.divisibility = 16 : i32}, %arg3: memref<*xf32> {tt.divisibility = 16 : i32}, %arg4: memref<*xf32> {tt.divisibility = 16 : i32}, %arg5: memref<*xf32> {tt.divisibility = 16 : i32}, %arg6: i32 {tt.divisibility = 16 : i32}, %arg7: i32 {tt.divisibility = 16 : i32}, %arg8: i32 {tt.divisibility = 16 : i32}, %arg9: i32 {tt.divisibility = 16 : i32}, %arg10: i32 {tt.divisibility = 16 : i32}, %arg11: i32 {tt.divisibility = 16 : i32}, %arg12: i32, %arg13: i32, %arg14: i32, %arg15: i32, %arg16: i32, %arg17: i32) {
    %cst = arith.constant 0.000000e+00 : f32
    %c31_i32 = arith.constant 31 : i32
    %c0 = arith.constant 0 : index
    %c32 = arith.constant 32 : index
    %c128 = arith.constant 128 : index
    %c0_i32 = arith.constant 0 : i32
    %c127_i32 = arith.constant 127 : i32
    %c1_i32 = arith.constant 1 : i32
    %c0_i64 = arith.constant 0 : i64
    %c32_i32 = arith.constant 32 : i32
    %c128_i32 = arith.constant 128 : i32
    %cast = memref.cast %arg5 : memref<*xf32> to memref<1xf32>
    %memspacecast = memref.memory_space_cast %cast : memref<1xf32> to memref<1xf32, #tptr.default_memory_space>
    %0 = ptr.to_ptr %memspacecast : memref<1xf32, #tptr.default_memory_space> -> <#tptr.default_memory_space>
    %1 = tensor.empty() : tensor<32x128xf32>
    %2 = linalg.fill ins(%cst : f32) outs(%1 : tensor<32x128xf32>) -> tensor<32x128xf32>
    %3 = arith.addi %arg7, %c127_i32 : i32
    %4 = arith.divsi %3, %c128_i32 : i32
    %5 = arith.divsi %arg15, %4 : i32
    %6 = arith.remsi %arg15, %4 : i32
    %7 = arith.muli %5, %c32_i32 : i32
    %8 = arith.index_cast %7 : i32 to index
    %9 = arith.muli %6, %c128_i32 : i32
    %10 = arith.index_cast %9 : i32 to index
    %11 = arith.index_cast %arg9 : i32 to index
    %12 = arith.muli %8, %11 : index
    %13 = arith.index_cast %arg10 : i32 to index
    %reinterpret_cast = memref.reinterpret_cast %arg2 to offset: [%8], sizes: [32], strides: [1] : memref<*xf32> to memref<32xf32, strided<[1], offset: ?>>
    %reinterpret_cast_0 = memref.reinterpret_cast %arg3 to offset: [%10], sizes: [128], strides: [1] : memref<*xf32> to memref<128xf32, strided<[1], offset: ?>>
    %14 = arith.addi %arg8, %c31_i32 : i32
    %15 = arith.divsi %14, %c32_i32 : i32
    %16 = arith.muli %arg10, %c32_i32 : i32
    %17 = arith.index_cast %16 : i32 to index
    %18:4 = scf.for %arg18 = %c0_i32 to %15 step %c1_i32 iter_args(%arg19 = %2, %arg20 = %c0, %arg21 = %12, %arg22 = %c0) -> (tensor<32x128xf32>, index, index, index)  : i32 {
      %44 = arith.addi %arg22, %10 : index
      %reinterpret_cast_8 = memref.reinterpret_cast %arg1 to offset: [%44], sizes: [32, 128], strides: [%13, 1] : memref<*xf32> to memref<32x128xf32, strided<[?, 1], offset: ?>>
      %reinterpret_cast_9 = memref.reinterpret_cast %arg0 to offset: [%arg21], sizes: [32, 32], strides: [%11, 1] : memref<*xf32> to memref<32x32xf32, strided<[?, 1], offset: ?>>
      %45 = arith.addi %8, %c32 : index
      %46 = arith.index_cast %arg6 : i32 to index
      %47 = arith.minsi %45, %46 : index
      %48 = arith.maxsi %47, %8 : index
      %49 = arith.subi %48, %8 : index
      %50 = arith.addi %arg20, %c32 : index
      %51 = arith.index_cast %arg8 : i32 to index
      %52 = arith.minsi %50, %51 : index
      %53 = arith.maxsi %52, %arg20 : index
      %54 = arith.subi %53, %arg20 : index
      %55 = arith.minsi %49, %c32 : index
      %56 = arith.minsi %54, %c32 : index
      %alloc_10 = memref.alloc() : memref<32x32xf32>
      %subview_11 = memref.subview %reinterpret_cast_9[0, 0] [%55, %56] [1, 1] : memref<32x32xf32, strided<[?, 1], offset: ?>> to memref<?x?xf32, strided<[?, 1], offset: ?>>
      %subview_12 = memref.subview %alloc_10[0, 0] [%55, %56] [1, 1] : memref<32x32xf32> to memref<?x?xf32, strided<[32, 1]>>
      memref.copy %subview_11, %subview_12 : memref<?x?xf32, strided<[?, 1], offset: ?>> to memref<?x?xf32, strided<[32, 1]>>
      %57 = bufferization.to_tensor %alloc_10 restrict writable : memref<32x32xf32> to tensor<32x32xf32>
      %58 = arith.addi %10, %c128 : index
      %59 = arith.index_cast %arg7 : i32 to index
      %60 = arith.minsi %58, %59 : index
      %61 = arith.maxsi %60, %10 : index
      %62 = arith.subi %61, %10 : index
      %63 = arith.minsi %62, %c128 : index
      %alloc_13 = memref.alloc() : memref<32x128xf32>
      %subview_14 = memref.subview %reinterpret_cast_8[0, 0] [%56, %63] [1, 1] : memref<32x128xf32, strided<[?, 1], offset: ?>> to memref<?x?xf32, strided<[?, 1], offset: ?>>
      %subview_15 = memref.subview %alloc_13[0, 0] [%56, %63] [1, 1] : memref<32x128xf32> to memref<?x?xf32, strided<[128, 1]>>
      memref.copy %subview_14, %subview_15 : memref<?x?xf32, strided<[?, 1], offset: ?>> to memref<?x?xf32, strided<[128, 1]>>
      %64 = bufferization.to_tensor %alloc_13 restrict writable : memref<32x128xf32> to tensor<32x128xf32>
      %65 = linalg.matmul ins(%57, %64 : tensor<32x32xf32>, tensor<32x128xf32>) outs(%2 : tensor<32x128xf32>) -> tensor<32x128xf32>
      %66 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%arg19, %65 : tensor<32x128xf32>, tensor<32x128xf32>) outs(%arg19 : tensor<32x128xf32>) {
      ^bb0(%in: f32, %in_16: f32, %out: f32):
        %69 = arith.addf %in, %in_16 : f32
        linalg.yield %69 : f32
      } -> tensor<32x128xf32>
      %67 = arith.addi %arg21, %c32 : index
      %68 = arith.addi %arg22, %17 : index
      scf.yield %66, %50, %67, %68 : tensor<32x128xf32>, index, index, index
    }
    %19 = arith.addi %8, %c32 : index
    %20 = arith.index_cast %arg6 : i32 to index
    %21 = arith.minsi %19, %20 : index
    %22 = arith.maxsi %21, %8 : index
    %23 = arith.subi %22, %8 : index
    %alloc = memref.alloc() : memref<32xf32>
    %subview = memref.subview %reinterpret_cast[0] [%23] [1] : memref<32xf32, strided<[1], offset: ?>> to memref<?xf32, strided<[1], offset: ?>>
    %subview_1 = memref.subview %alloc[0] [%23] [1] : memref<32xf32> to memref<?xf32, strided<[1]>>
    memref.copy %subview, %subview_1 : memref<?xf32, strided<[1], offset: ?>> to memref<?xf32, strided<[1]>>
    %24 = bufferization.to_tensor %alloc restrict writable : memref<32xf32> to tensor<32xf32>
    %expanded = tensor.expand_shape %24 [[0, 1]] output_shape [32, 1] : tensor<32xf32> into tensor<32x1xf32>
    %25 = linalg.generic {indexing_maps = [#map1, #map], iterator_types = ["parallel", "parallel"]} ins(%expanded : tensor<32x1xf32>) outs(%1 : tensor<32x128xf32>) attrs =  {broadcastDims = array<i64: 1>} {
    ^bb0(%in: f32, %out: f32):
      linalg.yield %in : f32
    } -> tensor<32x128xf32>
    %26 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%25, %18#0 : tensor<32x128xf32>, tensor<32x128xf32>) outs(%25 : tensor<32x128xf32>) {
    ^bb0(%in: f32, %in_8: f32, %out: f32):
      %44 = arith.mulf %in, %in_8 : f32
      linalg.yield %44 : f32
    } -> tensor<32x128xf32>
    %27 = arith.addi %10, %c128 : index
    %28 = arith.index_cast %arg7 : i32 to index
    %29 = arith.minsi %27, %28 : index
    %30 = arith.maxsi %29, %10 : index
    %31 = arith.subi %30, %10 : index
    %alloc_2 = memref.alloc() : memref<128xf32>
    %subview_3 = memref.subview %reinterpret_cast_0[0] [%31] [1] : memref<128xf32, strided<[1], offset: ?>> to memref<?xf32, strided<[1], offset: ?>>
    %subview_4 = memref.subview %alloc_2[0] [%31] [1] : memref<128xf32> to memref<?xf32, strided<[1]>>
    memref.copy %subview_3, %subview_4 : memref<?xf32, strided<[1], offset: ?>> to memref<?xf32, strided<[1]>>
    %32 = bufferization.to_tensor %alloc_2 restrict writable : memref<128xf32> to tensor<128xf32>
    %expanded_5 = tensor.expand_shape %32 [[0, 1]] output_shape [128, 1] : tensor<128xf32> into tensor<128x1xf32>
    %33 = tensor.empty() : tensor<1x128xf32>
    %transposed = linalg.transpose ins(%expanded_5 : tensor<128x1xf32>) outs(%33 : tensor<1x128xf32>) permutation = [1, 0] 
    %34 = linalg.generic {indexing_maps = [#map2, #map], iterator_types = ["parallel", "parallel"]} ins(%transposed : tensor<1x128xf32>) outs(%1 : tensor<32x128xf32>) attrs =  {broadcastDims = array<i64: 0>} {
    ^bb0(%in: f32, %out: f32):
      linalg.yield %in : f32
    } -> tensor<32x128xf32>
    %35 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%34, %26 : tensor<32x128xf32>, tensor<32x128xf32>) outs(%34 : tensor<32x128xf32>) {
    ^bb0(%in: f32, %in_8: f32, %out: f32):
      %44 = arith.mulf %in, %in_8 : f32
      linalg.yield %44 : f32
    } -> tensor<32x128xf32>
    %36 = tptr.ptrtoint %0 : <#tptr.default_memory_space> to i64
    %37 = arith.cmpi ne, %36, %c0_i64 : i64
    %38 = scf.if %37 -> (tensor<32x128xf32>) {
      %reinterpret_cast_8 = memref.reinterpret_cast %arg5 to offset: [%10], sizes: [128], strides: [1] : memref<*xf32> to memref<128xf32, strided<[1], offset: ?>>
      %alloc_9 = memref.alloc() : memref<128xf32>
      %subview_10 = memref.subview %reinterpret_cast_8[0] [%31] [1] : memref<128xf32, strided<[1], offset: ?>> to memref<?xf32, strided<[1], offset: ?>>
      %subview_11 = memref.subview %alloc_9[0] [%31] [1] : memref<128xf32> to memref<?xf32, strided<[1]>>
      memref.copy %subview_10, %subview_11 : memref<?xf32, strided<[1], offset: ?>> to memref<?xf32, strided<[1]>>
      %44 = bufferization.to_tensor %alloc_9 restrict writable : memref<128xf32> to tensor<128xf32>
      %expanded_12 = tensor.expand_shape %44 [[0, 1]] output_shape [1, 128] : tensor<128xf32> into tensor<1x128xf32>
      %45 = linalg.generic {indexing_maps = [#map2, #map], iterator_types = ["parallel", "parallel"]} ins(%expanded_12 : tensor<1x128xf32>) outs(%1 : tensor<32x128xf32>) attrs =  {broadcastDims = array<i64: 0>} {
      ^bb0(%in: f32, %out: f32):
        linalg.yield %in : f32
      } -> tensor<32x128xf32>
      %46 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%35, %45 : tensor<32x128xf32>, tensor<32x128xf32>) outs(%35 : tensor<32x128xf32>) {
      ^bb0(%in: f32, %in_13: f32, %out: f32):
        %47 = arith.addf %in, %in_13 : f32
        linalg.yield %47 : f32
      } -> tensor<32x128xf32>
      scf.yield %46 : tensor<32x128xf32>
    } else {
      scf.yield %35 : tensor<32x128xf32>
    }
    %39 = arith.index_cast %arg11 : i32 to index
    %40 = arith.muli %8, %39 : index
    %41 = arith.addi %40, %10 : index
    %reinterpret_cast_6 = memref.reinterpret_cast %arg4 to offset: [%41], sizes: [32, 128], strides: [%39, 1] : memref<*xf32> to memref<32x128xf32, strided<[?, 1], offset: ?>>
    %42 = arith.minsi %23, %c32 : index
    %43 = arith.minsi %31, %c128 : index
    %extracted_slice = tensor.extract_slice %38[0, 0] [%42, %43] [1, 1] : tensor<32x128xf32> to tensor<?x?xf32>
    %subview_7 = memref.subview %reinterpret_cast_6[0, 0] [%42, %43] [1, 1] : memref<32x128xf32, strided<[?, 1], offset: ?>> to memref<?x?xf32, strided<[?, 1], offset: ?>>
    bufferization.materialize_in_destination %extracted_slice in writable %subview_7 : (tensor<?x?xf32>, memref<?x?xf32, strided<[?, 1], offset: ?>>) -> ()
    return
  }
}

