module {
  tt.func public @awq_dequantize_kernel(%arg0: !tt.ptr<i32> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 256, 64>, tts.parent_shape = array<i64: 16384>, tts.parent_strides = array<i64: 1>}, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 8, 512>, tts.parent_shape = array<i64: 4096>, tts.parent_strides = array<i64: 1>}, %arg2: !tt.ptr<i32> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 8, 64>, tts.parent_shape = array<i64: 512>, tts.parent_strides = array<i64: 1>}, %arg3: i32 {tt.divisibility = 16 : i32}, %arg4: !tt.ptr<f16> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 256, 512>, tts.parent_shape = array<i64: 131072>, tts.parent_strides = array<i64: 1>}, %arg5: i32 {tt.divisibility = 16 : i32}, %arg6: i32 {tt.divisibility = 16 : i32}) attributes {noinline = false, tts.assume_disjoint_args, tts.grid = array<i64: 2, 8, 1>} {
    %cst = arith.constant 0.000000e+00 : f16
    %c512 = arith.constant 512 : index
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c0_i32 = arith.constant 0 : i32
    %c256 = arith.constant 256 : index
    %c32 = arith.constant 32 : index
    %c64 = arith.constant 64 : index
    %c8_i32 = arith.constant 8 : i32
    %c512_i32 = arith.constant 512 : i32
    %c32_i32 = arith.constant 32 : i32
    %c64_i32 = arith.constant 64 : i32
    %c256_i32 = arith.constant 256 : i32
    %cst_0 = arith.constant dense<15> : tensor<32x256xi32>
    %cst_1 = arith.constant dense<4> : tensor<8xi32>
    %cst_2 = arith.constant dense<4> : tensor<2xi32>
    %0 = tt.get_program_id x : i32
    %1 = tt.get_program_id y : i32
    %2 = arith.muli %1, %c32_i32 : i32
    %3 = arith.index_cast %2 : i32 to index
    %4 = arith.muli %0, %c32_i32 : i32
    %5 = arith.index_cast %4 : i32 to index
    %6 = arith.muli %0, %c256_i32 : i32
    %7 = arith.index_cast %6 : i32 to index
    %8 = arith.muli %3, %c64 : index
    %9 = tts.make_tptr %arg0 to sizes: [32, 32], strides: [%c64, 1], offsets: [%8, %5], shape: [0, 0], order: [] : <i32> to tensor<32x32x!tt.ptr<i32>>
    %10 = arith.addi %3, %c32 : index
    %11 = arith.minsi %10, %c256 : index
    %12 = arith.maxsi %11, %3 : index
    %13 = arith.subi %12, %3 : index
    %14 = arith.addi %5, %c32 : index
    %15 = arith.minsi %14, %c64 : index
    %16 = arith.maxsi %15, %5 : index
    %17 = arith.subi %16, %5 : index
    %18 = arith.minsi %13, %c32 : index
    %19 = arith.minsi %17, %c32 : index
    %20 = "tts.load"(%9, %18, %19, %c0_i32) <{operandSegmentSizes = array<i32: 1, 2, 1>, static_mask_dims = array<i64: -9223372036854775808, -9223372036854775808>}> : (tensor<32x32x!tt.ptr<i32>>, index, index, i32) -> tensor<32x32xi32>
    %21 = tt.join %20, %20 : tensor<32x32xi32> -> tensor<32x32x2xi32>
    %22 = tt.reshape %21 : tensor<32x32x2xi32> -> tensor<32x64xi32>
    %23 = tt.join %22, %22 : tensor<32x64xi32> -> tensor<32x64x2xi32>
    %24 = tt.reshape %23 : tensor<32x64x2xi32> -> tensor<32x128xi32>
    %25 = tt.join %24, %24 : tensor<32x128xi32> -> tensor<32x128x2xi32>
    %26 = tt.reshape %25 : tensor<32x128x2xi32> -> tensor<32x256xi32>
    %27 = tt.make_range {end = 2 : i32, start = 0 : i32} : tensor<2xi32>
    %28 = arith.muli %27, %cst_2 : tensor<2xi32>
    %29 = tt.expand_dims %28 {axis = 0 : i32} : tensor<2xi32> -> tensor<1x2xi32>
    %30 = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
    %31 = tt.expand_dims %30 {axis = 1 : i32} : tensor<4xi32> -> tensor<4x1xi32>
    %32 = tt.broadcast %29 : tensor<1x2xi32> -> tensor<4x2xi32>
    %33 = tt.broadcast %31 : tensor<4x1xi32> -> tensor<4x2xi32>
    %34 = arith.addi %32, %33 : tensor<4x2xi32>
    %35 = tt.reshape %34 : tensor<4x2xi32> -> tensor<8xi32>
    %36 = arith.muli %35, %cst_1 : tensor<8xi32>
    %37 = tt.expand_dims %36 {axis = 0 : i32} : tensor<8xi32> -> tensor<1x8xi32>
    %38 = tt.broadcast %37 : tensor<1x8xi32> -> tensor<1024x8xi32>
    %39 = tt.reshape %38 : tensor<1024x8xi32> -> tensor<32x256xi32>
    %40 = arith.shrsi %26, %39 : tensor<32x256xi32>
    %41 = arith.andi %40, %cst_0 : tensor<32x256xi32>
    %42 = arith.divsi %2, %c32_i32 : i32
    %43 = arith.muli %42, %c64_i32 : i32
    %44 = arith.index_cast %43 : i32 to index
    %45 = arith.cmpi slt, %42, %c8_i32 : i32
    %46 = tts.make_tptr %arg2 to sizes: [1, 32], strides: [0, 1], offsets: [%44, %5], shape: [0, 0], order: [] : <i32> to tensor<1x32x!tt.ptr<i32>>
    %47 = arith.select %45, %c1, %c0 : index
    %48 = arith.select %45, %17, %c0 : index
    %49 = "tts.load"(%46, %47, %48, %c0_i32) <{operandSegmentSizes = array<i32: 1, 2, 1>, static_mask_dims = array<i64: -9223372036854775808, -9223372036854775808>}> : (tensor<1x32x!tt.ptr<i32>>, index, index, i32) -> tensor<1x32xi32>
    %50 = tt.join %49, %49 : tensor<1x32xi32> -> tensor<1x32x2xi32>
    %51 = tt.reshape %50 : tensor<1x32x2xi32> -> tensor<1x64xi32>
    %52 = tt.join %51, %51 : tensor<1x64xi32> -> tensor<1x64x2xi32>
    %53 = tt.reshape %52 : tensor<1x64x2xi32> -> tensor<1x128xi32>
    %54 = tt.join %53, %53 : tensor<1x128xi32> -> tensor<1x128x2xi32>
    %55 = tt.reshape %54 : tensor<1x128x2xi32> -> tensor<1x256xi32>
    %56 = tt.broadcast %55 : tensor<1x256xi32> -> tensor<32x256xi32>
    %57 = arith.shrsi %56, %39 : tensor<32x256xi32>
    %58 = arith.andi %57, %cst_0 : tensor<32x256xi32>
    %59 = arith.muli %42, %c512_i32 : i32
    %60 = arith.index_cast %59 : i32 to index
    %61 = tts.make_tptr %arg1 to sizes: [1, 256], strides: [0, 1], offsets: [%60, %7], shape: [0, 0], order: [] : <f16> to tensor<1x256x!tt.ptr<f16>>
    %62 = arith.addi %7, %c256 : index
    %63 = arith.minsi %62, %c512 : index
    %64 = arith.maxsi %63, %7 : index
    %65 = arith.subi %64, %7 : index
    %66 = arith.select %45, %65, %c0 : index
    %67 = "tts.load"(%61, %47, %66, %cst) <{operandSegmentSizes = array<i32: 1, 2, 1>, static_mask_dims = array<i64: -9223372036854775808, -9223372036854775808>}> : (tensor<1x256x!tt.ptr<f16>>, index, index, f16) -> tensor<1x256xf16>
    %68 = tt.broadcast %67 : tensor<1x256xf16> -> tensor<32x256xf16>
    %69 = arith.subi %41, %58 : tensor<32x256xi32>
    %70 = arith.sitofp %69 : tensor<32x256xi32> to tensor<32x256xf16>
    %71 = arith.mulf %70, %68 : tensor<32x256xf16>
    %72 = arith.muli %3, %c512 : index
    %73 = tts.make_tptr %arg4 to sizes: [32, 256], strides: [%c512, 1], offsets: [%72, %7], shape: [0, 0], order: [] : <f16> to tensor<32x256x!tt.ptr<f16>>
    %74 = arith.minsi %65, %c256 : index
    "tts.store"(%73, %71, %18, %74) <{static_mask_dims = array<i64: -9223372036854775808, -9223372036854775808>}> : (tensor<32x256x!tt.ptr<f16>>, tensor<32x256xf16>, index, index) -> ()
    tt.return
  }
}

