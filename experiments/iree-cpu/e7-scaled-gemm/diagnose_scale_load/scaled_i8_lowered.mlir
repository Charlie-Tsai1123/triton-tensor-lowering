#map = affine_map<(d0, d1) -> (d0, d1)>
#map1 = affine_map<(d0, d1) -> (d0, 0)>
#map2 = affine_map<(d0, d1) -> (0, d1)>
module {
  func.func @scaled_mm_kernel(%arg0: memref<*xi8> {tt.divisibility = 16 : i32}, %arg1: memref<*xi8> {tt.divisibility = 16 : i32}, %arg2: memref<*xf32> {tt.divisibility = 16 : i32}, %arg3: memref<*xf32> {tt.divisibility = 16 : i32}, %arg4: memref<*xf32> {tt.divisibility = 16 : i32}, %arg5: memref<*xf32> {tt.divisibility = 16 : i32}, %arg6: i32 {tt.divisibility = 16 : i32}, %arg7: i32 {tt.divisibility = 16 : i32}, %arg8: i32 {tt.divisibility = 16 : i32}, %arg9: i32 {tt.divisibility = 16 : i32}, %arg10: i32 {tt.divisibility = 16 : i32}, %arg11: i32 {tt.divisibility = 16 : i32}, %arg12: i32, %arg13: i32, %arg14: i32, %arg15: i32, %arg16: i32, %arg17: i32) {
    %c128_i32 = arith.constant 128 : i32
    %c32_i32 = arith.constant 32 : i32
    %c32 = arith.constant 32 : index
    %c128 = arith.constant 128 : index
    %c0_i32 = arith.constant 0 : i32
    %c0_i64 = arith.constant 0 : i64
    %c1_i32 = arith.constant 1 : i32
    %c127_i32 = arith.constant 127 : i32
    %c31_i32 = arith.constant 31 : i32
    %c0 = arith.constant 0 : index
    %cast = memref.cast %arg5 : memref<*xf32> to memref<1xf32>
    %memspacecast = memref.memory_space_cast %cast : memref<1xf32> to memref<1xf32, #tptr.default_memory_space>
    %0 = ptr.to_ptr %memspacecast : memref<1xf32, #tptr.default_memory_space> -> <#tptr.default_memory_space>
    %1 = tensor.empty() : tensor<32x128xi32>
    %2 = linalg.fill ins(%c0_i32 : i32) outs(%1 : tensor<32x128xi32>) -> tensor<32x128xi32>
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
    %18:4 = scf.for %arg18 = %c0_i32 to %15 step %c1_i32 iter_args(%arg19 = %2, %arg20 = %c0, %arg21 = %12, %arg22 = %c0) -> (tensor<32x128xi32>, index, index, index)  : i32 {
      %46 = arith.addi %arg22, %10 : index
      %reinterpret_cast_8 = memref.reinterpret_cast %arg1 to offset: [%46], sizes: [32, 128], strides: [%13, 1] : memref<*xi8> to memref<32x128xi8, strided<[?, 1], offset: ?>>
      %reinterpret_cast_9 = memref.reinterpret_cast %arg0 to offset: [%arg21], sizes: [32, 32], strides: [%11, 1] : memref<*xi8> to memref<32x32xi8, strided<[?, 1], offset: ?>>
      %47 = arith.addi %8, %c32 : index
      %48 = arith.index_cast %arg6 : i32 to index
      %49 = arith.minsi %47, %48 : index
      %50 = arith.maxsi %49, %8 : index
      %51 = arith.subi %50, %8 : index
      %52 = arith.addi %arg20, %c32 : index
      %53 = arith.index_cast %arg8 : i32 to index
      %54 = arith.minsi %52, %53 : index
      %55 = arith.maxsi %54, %arg20 : index
      %56 = arith.subi %55, %arg20 : index
      %57 = arith.minsi %51, %c32 : index
      %58 = arith.minsi %56, %c32 : index
      %alloc_10 = memref.alloc() : memref<32x32xi8>
      %subview_11 = memref.subview %reinterpret_cast_9[0, 0] [%57, %58] [1, 1] : memref<32x32xi8, strided<[?, 1], offset: ?>> to memref<?x?xi8, strided<[?, 1], offset: ?>>
      %subview_12 = memref.subview %alloc_10[0, 0] [%57, %58] [1, 1] : memref<32x32xi8> to memref<?x?xi8, strided<[32, 1]>>
      memref.copy %subview_11, %subview_12 : memref<?x?xi8, strided<[?, 1], offset: ?>> to memref<?x?xi8, strided<[32, 1]>>
      %59 = bufferization.to_tensor %alloc_10 restrict writable : memref<32x32xi8> to tensor<32x32xi8>
      %60 = arith.addi %10, %c128 : index
      %61 = arith.index_cast %arg7 : i32 to index
      %62 = arith.minsi %60, %61 : index
      %63 = arith.maxsi %62, %10 : index
      %64 = arith.subi %63, %10 : index
      %65 = arith.minsi %64, %c128 : index
      %alloc_13 = memref.alloc() : memref<32x128xi8>
      %subview_14 = memref.subview %reinterpret_cast_8[0, 0] [%58, %65] [1, 1] : memref<32x128xi8, strided<[?, 1], offset: ?>> to memref<?x?xi8, strided<[?, 1], offset: ?>>
      %subview_15 = memref.subview %alloc_13[0, 0] [%58, %65] [1, 1] : memref<32x128xi8> to memref<?x?xi8, strided<[128, 1]>>
      memref.copy %subview_14, %subview_15 : memref<?x?xi8, strided<[?, 1], offset: ?>> to memref<?x?xi8, strided<[128, 1]>>
      %66 = bufferization.to_tensor %alloc_13 restrict writable : memref<32x128xi8> to tensor<32x128xi8>
      %67 = linalg.matmul ins(%59, %66 : tensor<32x32xi8>, tensor<32x128xi8>) outs(%2 : tensor<32x128xi32>) -> tensor<32x128xi32>
      %68 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%arg19, %67 : tensor<32x128xi32>, tensor<32x128xi32>) outs(%arg19 : tensor<32x128xi32>) {
      ^bb0(%in: i32, %in_16: i32, %out: i32):
        %71 = arith.addi %in, %in_16 : i32
        linalg.yield %71 : i32
      } -> tensor<32x128xi32>
      %69 = arith.addi %arg21, %c32 : index
      %70 = arith.addi %arg22, %17 : index
      scf.yield %68, %52, %69, %70 : tensor<32x128xi32>, index, index, index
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
    %25 = tensor.empty() : tensor<32x128xf32>
    %26 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel"]} ins(%18#0 : tensor<32x128xi32>) outs(%25 : tensor<32x128xf32>) {
    ^bb0(%in: i32, %out: f32):
      %46 = arith.sitofp %in : i32 to f32
      linalg.yield %46 : f32
    } -> tensor<32x128xf32>
    %27 = linalg.generic {indexing_maps = [#map1, #map], iterator_types = ["parallel", "parallel"]} ins(%expanded : tensor<32x1xf32>) outs(%25 : tensor<32x128xf32>) attrs =  {broadcastDims = array<i64: 1>} {
    ^bb0(%in: f32, %out: f32):
      linalg.yield %in : f32
    } -> tensor<32x128xf32>
    %28 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%27, %26 : tensor<32x128xf32>, tensor<32x128xf32>) outs(%27 : tensor<32x128xf32>) {
    ^bb0(%in: f32, %in_8: f32, %out: f32):
      %46 = arith.mulf %in, %in_8 : f32
      linalg.yield %46 : f32
    } -> tensor<32x128xf32>
    %29 = arith.addi %10, %c128 : index
    %30 = arith.index_cast %arg7 : i32 to index
    %31 = arith.minsi %29, %30 : index
    %32 = arith.maxsi %31, %10 : index
    %33 = arith.subi %32, %10 : index
    %alloc_2 = memref.alloc() : memref<128xf32>
    %subview_3 = memref.subview %reinterpret_cast_0[0] [%33] [1] : memref<128xf32, strided<[1], offset: ?>> to memref<?xf32, strided<[1], offset: ?>>
    %subview_4 = memref.subview %alloc_2[0] [%33] [1] : memref<128xf32> to memref<?xf32, strided<[1]>>
    memref.copy %subview_3, %subview_4 : memref<?xf32, strided<[1], offset: ?>> to memref<?xf32, strided<[1]>>
    %34 = bufferization.to_tensor %alloc_2 restrict writable : memref<128xf32> to tensor<128xf32>
    %expanded_5 = tensor.expand_shape %34 [[0, 1]] output_shape [128, 1] : tensor<128xf32> into tensor<128x1xf32>
    %35 = tensor.empty() : tensor<1x128xf32>
    %transposed = linalg.transpose ins(%expanded_5 : tensor<128x1xf32>) outs(%35 : tensor<1x128xf32>) permutation = [1, 0] 
    %36 = linalg.generic {indexing_maps = [#map2, #map], iterator_types = ["parallel", "parallel"]} ins(%transposed : tensor<1x128xf32>) outs(%25 : tensor<32x128xf32>) attrs =  {broadcastDims = array<i64: 0>} {
    ^bb0(%in: f32, %out: f32):
      linalg.yield %in : f32
    } -> tensor<32x128xf32>
    %37 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%36, %28 : tensor<32x128xf32>, tensor<32x128xf32>) outs(%36 : tensor<32x128xf32>) {
    ^bb0(%in: f32, %in_8: f32, %out: f32):
      %46 = arith.mulf %in, %in_8 : f32
      linalg.yield %46 : f32
    } -> tensor<32x128xf32>
    %38 = tptr.ptrtoint %0 : <#tptr.default_memory_space> to i64
    %39 = arith.cmpi ne, %38, %c0_i64 : i64
    %40 = scf.if %39 -> (tensor<32x128xf32>) {
      %reinterpret_cast_8 = memref.reinterpret_cast %arg5 to offset: [%10], sizes: [128], strides: [1] : memref<*xf32> to memref<128xf32, strided<[1], offset: ?>>
      %alloc_9 = memref.alloc() : memref<128xf32>
      %subview_10 = memref.subview %reinterpret_cast_8[0] [%33] [1] : memref<128xf32, strided<[1], offset: ?>> to memref<?xf32, strided<[1], offset: ?>>
      %subview_11 = memref.subview %alloc_9[0] [%33] [1] : memref<128xf32> to memref<?xf32, strided<[1]>>
      memref.copy %subview_10, %subview_11 : memref<?xf32, strided<[1], offset: ?>> to memref<?xf32, strided<[1]>>
      %46 = bufferization.to_tensor %alloc_9 restrict writable : memref<128xf32> to tensor<128xf32>
      %expanded_12 = tensor.expand_shape %46 [[0, 1]] output_shape [1, 128] : tensor<128xf32> into tensor<1x128xf32>
      %47 = linalg.generic {indexing_maps = [#map2, #map], iterator_types = ["parallel", "parallel"]} ins(%expanded_12 : tensor<1x128xf32>) outs(%25 : tensor<32x128xf32>) attrs =  {broadcastDims = array<i64: 0>} {
      ^bb0(%in: f32, %out: f32):
        linalg.yield %in : f32
      } -> tensor<32x128xf32>
      %48 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%37, %47 : tensor<32x128xf32>, tensor<32x128xf32>) outs(%37 : tensor<32x128xf32>) {
      ^bb0(%in: f32, %in_13: f32, %out: f32):
        %49 = arith.addf %in, %in_13 : f32
        linalg.yield %49 : f32
      } -> tensor<32x128xf32>
      scf.yield %48 : tensor<32x128xf32>
    } else {
      scf.yield %37 : tensor<32x128xf32>
    }
    %41 = arith.index_cast %arg11 : i32 to index
    %42 = arith.muli %8, %41 : index
    %43 = arith.addi %42, %10 : index
    %reinterpret_cast_6 = memref.reinterpret_cast %arg4 to offset: [%43], sizes: [32, 128], strides: [%41, 1] : memref<*xf32> to memref<32x128xf32, strided<[?, 1], offset: ?>>
    %44 = arith.minsi %23, %c32 : index
    %45 = arith.minsi %33, %c128 : index
    %extracted_slice = tensor.extract_slice %40[0, 0] [%44, %45] [1, 1] : tensor<32x128xf32> to tensor<?x?xf32>
    %subview_7 = memref.subview %reinterpret_cast_6[0, 0] [%44, %45] [1, 1] : memref<32x128xf32, strided<[?, 1], offset: ?>> to memref<?x?xf32, strided<[?, 1], offset: ?>>
    bufferization.materialize_in_destination %extracted_slice in writable %subview_7 : (tensor<?x?xf32>, memref<?x?xf32, strided<[?, 1], offset: ?>>) -> ()
    return
  }
}

