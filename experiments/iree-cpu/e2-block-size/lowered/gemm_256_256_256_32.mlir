#map = affine_map<(d0, d1) -> (d0, d1)>
module {
  func.func @matmul_kernel(%arg0: memref<*xf32>, %arg1: memref<*xf32>, %arg2: memref<*xf32>, %arg3: i32, %arg4: i32, %arg5: i32, %arg6: i32, %arg7: i32, %arg8: i32) {
    %cst = arith.constant 0.000000e+00 : f32
    %c256 = arith.constant 256 : index
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c8_i32 = arith.constant 8 : i32
    %c32_i32 = arith.constant 32 : i32
    %c256_i32 = arith.constant 256 : i32
    %0 = tensor.empty() : tensor<256x256xf32>
    %1 = linalg.fill ins(%cst : f32) outs(%0 : tensor<256x256xf32>) -> tensor<256x256xf32>
    %2 = arith.muli %arg6, %c256_i32 : i32
    %3 = arith.index_cast %2 : i32 to index
    %4 = arith.muli %arg7, %c256_i32 : i32
    %5 = arith.index_cast %4 : i32 to index
    %6 = arith.muli %3, %c256 : index
    %7 = scf.for %arg9 = %c0_i32 to %c8_i32 step %c1_i32 iter_args(%arg10 = %1) -> (tensor<256x256xf32>)  : i32 {
      %9 = arith.muli %arg9, %c32_i32 : i32
      %10 = arith.index_cast %9 : i32 to index
      %11 = arith.addi %6, %10 : index
      %reinterpret_cast_0 = memref.reinterpret_cast %arg0 to offset: [%11], sizes: [256, 32], strides: [256, 1] : memref<*xf32> to memref<256x32xf32, strided<[256, 1], offset: ?>>
      %alloc = memref.alloc() : memref<256x32xf32>
      memref.copy %reinterpret_cast_0, %alloc : memref<256x32xf32, strided<[256, 1], offset: ?>> to memref<256x32xf32>
      %12 = bufferization.to_tensor %alloc restrict writable : memref<256x32xf32> to tensor<256x32xf32>
      %13 = arith.muli %10, %c256 : index
      %14 = arith.addi %13, %5 : index
      %reinterpret_cast_1 = memref.reinterpret_cast %arg1 to offset: [%14], sizes: [32, 256], strides: [256, 1] : memref<*xf32> to memref<32x256xf32, strided<[256, 1], offset: ?>>
      %alloc_2 = memref.alloc() : memref<32x256xf32>
      memref.copy %reinterpret_cast_1, %alloc_2 : memref<32x256xf32, strided<[256, 1], offset: ?>> to memref<32x256xf32>
      %15 = bufferization.to_tensor %alloc_2 restrict writable : memref<32x256xf32> to tensor<32x256xf32>
      %16 = linalg.matmul ins(%12, %15 : tensor<256x32xf32>, tensor<32x256xf32>) outs(%1 : tensor<256x256xf32>) -> tensor<256x256xf32>
      %17 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%arg10, %16 : tensor<256x256xf32>, tensor<256x256xf32>) outs(%arg10 : tensor<256x256xf32>) {
      ^bb0(%in: f32, %in_3: f32, %out: f32):
        %18 = arith.addf %in, %in_3 : f32
        linalg.yield %18 : f32
      } -> tensor<256x256xf32>
      scf.yield %17 : tensor<256x256xf32>
    }
    %8 = arith.addi %6, %5 : index
    %reinterpret_cast = memref.reinterpret_cast %arg2 to offset: [%8], sizes: [256, 256], strides: [256, 1] : memref<*xf32> to memref<256x256xf32, strided<[256, 1], offset: ?>>
    bufferization.materialize_in_destination %7 in writable %reinterpret_cast : (tensor<256x256xf32>, memref<256x256xf32, strided<[256, 1], offset: ?>>) -> ()
    return
  }
}

