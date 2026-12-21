module {
  func.func @matmul_kernel(%arg0: memref<*xf32>, %arg1: memref<*xf32>, %arg2: memref<*xf32>, %arg3: i32, %arg4: i32, %arg5: i32, %arg6: i32, %arg7: i32, %arg8: i32) {
    %cst = arith.constant 0.000000e+00 : f32
    %c256 = arith.constant 256 : index
    %c256_i32 = arith.constant 256 : i32
    %0 = arith.muli %arg6, %c256_i32 : i32
    %1 = arith.index_cast %0 : i32 to index
    %2 = arith.muli %arg7, %c256_i32 : i32
    %3 = arith.index_cast %2 : i32 to index
    %4 = arith.muli %1, %c256 : index
    %reinterpret_cast = memref.reinterpret_cast %arg0 to offset: [%4], sizes: [256, 256], strides: [256, 1] : memref<*xf32> to memref<256x256xf32, strided<[256, 1], offset: ?>>
    %alloc = memref.alloc() : memref<256x256xf32>
    memref.copy %reinterpret_cast, %alloc : memref<256x256xf32, strided<[256, 1], offset: ?>> to memref<256x256xf32>
    %5 = bufferization.to_tensor %alloc restrict writable : memref<256x256xf32> to tensor<256x256xf32>
    %reinterpret_cast_0 = memref.reinterpret_cast %arg1 to offset: [%3], sizes: [256, 256], strides: [256, 1] : memref<*xf32> to memref<256x256xf32, strided<[256, 1], offset: ?>>
    %alloc_1 = memref.alloc() : memref<256x256xf32>
    memref.copy %reinterpret_cast_0, %alloc_1 : memref<256x256xf32, strided<[256, 1], offset: ?>> to memref<256x256xf32>
    %6 = bufferization.to_tensor %alloc_1 restrict writable : memref<256x256xf32> to tensor<256x256xf32>
    %7 = tensor.empty() : tensor<256x256xf32>
    %8 = linalg.fill ins(%cst : f32) outs(%7 : tensor<256x256xf32>) -> tensor<256x256xf32>
    %9 = linalg.matmul ins(%5, %6 : tensor<256x256xf32>, tensor<256x256xf32>) outs(%8 : tensor<256x256xf32>) -> tensor<256x256xf32>
    %10 = arith.addi %4, %3 : index
    %reinterpret_cast_2 = memref.reinterpret_cast %arg2 to offset: [%10], sizes: [256, 256], strides: [256, 1] : memref<*xf32> to memref<256x256xf32, strided<[256, 1], offset: ?>>
    bufferization.materialize_in_destination %9 in writable %reinterpret_cast_2 : (tensor<256x256xf32>, memref<256x256xf32, strided<[256, 1], offset: ?>>) -> ()
    return
  }
}

