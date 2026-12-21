module {
  tt.func public @awq_dequantize_kernel(%arg0: !tt.ptr<i32> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 256, 64>, tts.parent_shape = array<i64: 16384>, tts.parent_strides = array<i64: 1>}, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 8, 512>, tts.parent_shape = array<i64: 4096>, tts.parent_strides = array<i64: 1>}, %arg2: !tt.ptr<i32> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 8, 64>, tts.parent_shape = array<i64: 512>, tts.parent_strides = array<i64: 1>}, %arg3: i32 {tt.divisibility = 16 : i32}, %arg4: !tt.ptr<f16> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 256, 512>, tts.parent_shape = array<i64: 131072>, tts.parent_strides = array<i64: 1>}, %arg5: i32 {tt.divisibility = 16 : i32}, %arg6: i32 {tt.divisibility = 16 : i32}) attributes {noinline = false, tts.assume_disjoint_args, tts.grid = array<i64: 2, 8, 1>} {
    %c8_i32 = arith.constant 8 : i32
    %cst = arith.constant dense<512> : tensor<256xi32>
    %cst_0 = arith.constant dense<512> : tensor<32x1xi32>
    %c512_i32 = arith.constant 512 : i32
    %cst_1 = arith.constant dense<64> : tensor<32xi32>
    %cst_2 = arith.constant dense<256> : tensor<32xi32>
    %cst_3 = arith.constant dense<64> : tensor<32x1xi32>
    %c32_i32 = arith.constant 32 : i32
    %c64_i32 = arith.constant 64 : i32
    %c256_i32 = arith.constant 256 : i32
    %cst_4 = arith.constant dense<0.000000e+00> : tensor<1x256xf16>
    %cst_5 = arith.constant dense<0> : tensor<1x32xi32>
    %cst_6 = arith.constant dense<0> : tensor<32x32xi32>
    %cst_7 = arith.constant dense<15> : tensor<32x256xi32>
    %cst_8 = arith.constant dense<4> : tensor<8xi32>
    %cst_9 = arith.constant dense<4> : tensor<2xi32>
    %0 = tt.get_program_id x : i32
    %1 = tt.get_program_id y : i32
    %2 = arith.muli %1, %c32_i32 : i32
    %3 = arith.index_cast %2 : i32 to index
    %4 = arith.index_cast %2 : i32 to index
    %5 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32>
    %6 = tt.splat %2 : i32 -> tensor<32xi32>
    %7 = arith.addi %6, %5 : tensor<32xi32>
    %8 = arith.muli %0, %c32_i32 : i32
    %9 = arith.index_cast %8 : i32 to index
    %10 = arith.index_cast %8 : i32 to index
    %11 = tt.splat %8 : i32 -> tensor<32xi32>
    %12 = arith.addi %11, %5 : tensor<32xi32>
    %13 = tt.expand_dims %7 {axis = 1 : i32} : tensor<32xi32> -> tensor<32x1xi32>
    %14 = arith.muli %13, %cst_3 : tensor<32x1xi32>
    %15 = tt.expand_dims %12 {axis = 0 : i32} : tensor<32xi32> -> tensor<1x32xi32>
    %16 = tt.broadcast %14 : tensor<32x1xi32> -> tensor<32x32xi32>
    %17 = tt.broadcast %15 : tensor<1x32xi32> -> tensor<32x32xi32>
    %18 = arith.addi %16, %17 : tensor<32x32xi32>
    %19 = arith.cmpi slt, %7, %cst_2 : tensor<32xi32>
    %20 = arith.cmpi slt, %12, %cst_1 : tensor<32xi32>
    %21 = tt.expand_dims %19 {axis = 1 : i32} : tensor<32xi1> -> tensor<32x1xi1>
    %22 = tt.expand_dims %20 {axis = 0 : i32} : tensor<32xi1> -> tensor<1x32xi1>
    %23 = tt.broadcast %21 : tensor<32x1xi1> -> tensor<32x32xi1>
    %24 = tt.broadcast %22 : tensor<1x32xi1> -> tensor<32x32xi1>
    %25 = arith.andi %23, %24 : tensor<32x32xi1>
    %26 = arith.muli %0, %c256_i32 : i32
    %27 = arith.index_cast %26 : i32 to index
    %28 = arith.index_cast %26 : i32 to index
    %29 = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32>
    %30 = tt.splat %26 : i32 -> tensor<256xi32>
    %31 = arith.addi %30, %29 : tensor<256xi32>
    %32 = arith.muli %13, %cst_0 : tensor<32x1xi32>
    %33 = tt.expand_dims %31 {axis = 0 : i32} : tensor<256xi32> -> tensor<1x256xi32>
    %34 = tt.broadcast %32 : tensor<32x1xi32> -> tensor<32x256xi32>
    %35 = tt.broadcast %33 : tensor<1x256xi32> -> tensor<32x256xi32>
    %36 = arith.addi %34, %35 : tensor<32x256xi32>
    %37 = arith.cmpi slt, %31, %cst : tensor<256xi32>
    %38 = tt.expand_dims %37 {axis = 0 : i32} : tensor<256xi1> -> tensor<1x256xi1>
    %39 = tt.broadcast %21 : tensor<32x1xi1> -> tensor<32x256xi1>
    %40 = tt.broadcast %38 : tensor<1x256xi1> -> tensor<32x256xi1>
    %41 = arith.andi %39, %40 : tensor<32x256xi1>
    %42 = tt.splat %arg0 : !tt.ptr<i32> -> tensor<32x32x!tt.ptr<i32>>
    %c64 = arith.constant 64 : index
    %c64_10 = arith.constant 64 : index
    %43 = arith.muli %4, %c64_10 : index
    %44 = tts.make_tptr %arg0 to sizes: [32, 32], strides: [%c64, 1], offsets: [%43, %10], shape: [0, 0], order: [] : <i32> to tensor<32x32x!tt.ptr<i32>>
    %45 = tt.addptr %42, %18 : tensor<32x32x!tt.ptr<i32>>, tensor<32x32xi32>
    %46 = arith.index_cast %2 : i32 to index
    %c32 = arith.constant 32 : index
    %47 = arith.addi %c32, %46 : index
    %c256 = arith.constant 256 : index
    %c256_11 = arith.constant 256 : index
    %48 = arith.minsi %47, %c256_11 : index
    %49 = arith.maxsi %48, %46 : index
    %50 = arith.subi %49, %46 : index
    %51 = arith.index_cast %8 : i32 to index
    %c32_12 = arith.constant 32 : index
    %52 = arith.addi %c32_12, %51 : index
    %c64_13 = arith.constant 64 : index
    %c64_14 = arith.constant 64 : index
    %53 = arith.minsi %52, %c64_14 : index
    %54 = arith.maxsi %53, %51 : index
    %55 = arith.subi %54, %51 : index
    %c32_15 = arith.constant 32 : index
    %56 = arith.minsi %50, %c32_15 : index
    %c32_16 = arith.constant 32 : index
    %57 = arith.minsi %c32_16, %55 : index
    %c0_i32 = arith.constant 0 : i32
    %58 = "tts.load"(%44, %56, %57, %c0_i32) <{operandSegmentSizes = array<i32: 1, 2, 1>, static_mask_dims = array<i64: -9223372036854775808, -9223372036854775808>}> : (tensor<32x32x!tt.ptr<i32>>, index, index, i32) -> tensor<32x32xi32>
    %59 = tt.join %58, %58 : tensor<32x32xi32> -> tensor<32x32x2xi32>
    %60 = tt.reshape %59 : tensor<32x32x2xi32> -> tensor<32x64xi32>
    %61 = tt.join %60, %60 : tensor<32x64xi32> -> tensor<32x64x2xi32>
    %62 = tt.reshape %61 : tensor<32x64x2xi32> -> tensor<32x128xi32>
    %63 = tt.join %62, %62 : tensor<32x128xi32> -> tensor<32x128x2xi32>
    %64 = tt.reshape %63 : tensor<32x128x2xi32> -> tensor<32x256xi32>
    %65 = tt.make_range {end = 2 : i32, start = 0 : i32} : tensor<2xi32>
    %66 = arith.muli %65, %cst_9 : tensor<2xi32>
    %67 = tt.expand_dims %66 {axis = 0 : i32} : tensor<2xi32> -> tensor<1x2xi32>
    %68 = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
    %69 = tt.expand_dims %68 {axis = 1 : i32} : tensor<4xi32> -> tensor<4x1xi32>
    %70 = tt.broadcast %67 : tensor<1x2xi32> -> tensor<4x2xi32>
    %71 = tt.broadcast %69 : tensor<4x1xi32> -> tensor<4x2xi32>
    %72 = arith.addi %70, %71 : tensor<4x2xi32>
    %73 = tt.reshape %72 : tensor<4x2xi32> -> tensor<8xi32>
    %74 = arith.muli %73, %cst_8 : tensor<8xi32>
    %75 = tt.expand_dims %74 {axis = 0 : i32} : tensor<8xi32> -> tensor<1x8xi32>
    %76 = tt.broadcast %75 : tensor<1x8xi32> -> tensor<1024x8xi32>
    %77 = tt.reshape %76 : tensor<1024x8xi32> -> tensor<32x256xi32>
    %78 = arith.shrsi %64, %77 : tensor<32x256xi32>
    %79 = arith.andi %78, %cst_7 : tensor<32x256xi32>
    %80 = arith.divsi %2, %c32_i32 : i32
    %81 = arith.muli %80, %c64_i32 : i32
    %82 = arith.index_cast %81 : i32 to index
    %83 = tt.splat %81 : i32 -> tensor<1x32xi32>
    %84 = arith.addi %83, %15 : tensor<1x32xi32>
    %85 = arith.cmpi slt, %80, %c8_i32 : i32
    %86 = tt.splat %85 : i1 -> tensor<1x32xi1>
    %87 = arith.andi %86, %22 : tensor<1x32xi1>
    %88 = tt.splat %arg2 : !tt.ptr<i32> -> tensor<1x32x!tt.ptr<i32>>
    %89 = tts.make_tptr %arg2 to sizes: [1, 32], strides: [0, 1], offsets: [%82, %9], shape: [0, 0], order: [] : <i32> to tensor<1x32x!tt.ptr<i32>>
    %90 = tt.addptr %88, %84 : tensor<1x32x!tt.ptr<i32>>, tensor<1x32xi32>
    %91 = arith.index_cast %8 : i32 to index
    %c32_17 = arith.constant 32 : index
    %92 = arith.addi %c32_17, %91 : index
    %c64_18 = arith.constant 64 : index
    %c64_19 = arith.constant 64 : index
    %93 = arith.minsi %92, %c64_19 : index
    %94 = arith.maxsi %93, %91 : index
    %95 = arith.subi %94, %91 : index
    %c1 = arith.constant 1 : index
    %c0 = arith.constant 0 : index
    %96 = arith.select %85, %c1, %c0 : index
    %c0_20 = arith.constant 0 : index
    %97 = arith.select %85, %95, %c0_20 : index
    %c0_i32_21 = arith.constant 0 : i32
    %98 = "tts.load"(%89, %96, %97, %c0_i32_21) <{operandSegmentSizes = array<i32: 1, 2, 1>, static_mask_dims = array<i64: -9223372036854775808, -9223372036854775808>}> : (tensor<1x32x!tt.ptr<i32>>, index, index, i32) -> tensor<1x32xi32>
    %99 = tt.join %98, %98 : tensor<1x32xi32> -> tensor<1x32x2xi32>
    %100 = tt.reshape %99 : tensor<1x32x2xi32> -> tensor<1x64xi32>
    %101 = tt.join %100, %100 : tensor<1x64xi32> -> tensor<1x64x2xi32>
    %102 = tt.reshape %101 : tensor<1x64x2xi32> -> tensor<1x128xi32>
    %103 = tt.join %102, %102 : tensor<1x128xi32> -> tensor<1x128x2xi32>
    %104 = tt.reshape %103 : tensor<1x128x2xi32> -> tensor<1x256xi32>
    %105 = tt.broadcast %104 : tensor<1x256xi32> -> tensor<32x256xi32>
    %106 = arith.shrsi %105, %77 : tensor<32x256xi32>
    %107 = arith.andi %106, %cst_7 : tensor<32x256xi32>
    %108 = arith.muli %80, %c512_i32 : i32
    %109 = arith.index_cast %108 : i32 to index
    %110 = tt.splat %108 : i32 -> tensor<1x256xi32>
    %111 = arith.addi %110, %33 : tensor<1x256xi32>
    %112 = tt.splat %85 : i1 -> tensor<1x256xi1>
    %113 = arith.andi %112, %38 : tensor<1x256xi1>
    %114 = tt.splat %arg1 : !tt.ptr<f16> -> tensor<1x256x!tt.ptr<f16>>
    %115 = tts.make_tptr %arg1 to sizes: [1, 256], strides: [0, 1], offsets: [%109, %28], shape: [0, 0], order: [] : <f16> to tensor<1x256x!tt.ptr<f16>>
    %116 = tt.addptr %114, %111 : tensor<1x256x!tt.ptr<f16>>, tensor<1x256xi32>
    %117 = arith.index_cast %26 : i32 to index
    %c256_22 = arith.constant 256 : index
    %118 = arith.addi %c256_22, %117 : index
    %c512 = arith.constant 512 : index
    %c512_23 = arith.constant 512 : index
    %119 = arith.minsi %118, %c512_23 : index
    %120 = arith.maxsi %119, %117 : index
    %121 = arith.subi %120, %117 : index
    %c1_24 = arith.constant 1 : index
    %c0_25 = arith.constant 0 : index
    %122 = arith.select %85, %c1_24, %c0_25 : index
    %c0_26 = arith.constant 0 : index
    %123 = arith.select %85, %121, %c0_26 : index
    %cst_27 = arith.constant 0.000000e+00 : f16
    %124 = "tts.load"(%115, %122, %123, %cst_27) <{operandSegmentSizes = array<i32: 1, 2, 1>, static_mask_dims = array<i64: -9223372036854775808, -9223372036854775808>}> : (tensor<1x256x!tt.ptr<f16>>, index, index, f16) -> tensor<1x256xf16>
    %125 = tt.broadcast %124 : tensor<1x256xf16> -> tensor<32x256xf16>
    %126 = arith.subi %79, %107 : tensor<32x256xi32>
    %127 = arith.sitofp %126 : tensor<32x256xi32> to tensor<32x256xf16>
    %128 = arith.mulf %127, %125 : tensor<32x256xf16>
    %129 = tt.splat %arg4 : !tt.ptr<f16> -> tensor<32x256x!tt.ptr<f16>>
    %c512_28 = arith.constant 512 : index
    %c512_29 = arith.constant 512 : index
    %130 = arith.muli %3, %c512_29 : index
    %131 = tts.make_tptr %arg4 to sizes: [32, 256], strides: [%c512_28, 1], offsets: [%130, %27], shape: [0, 0], order: [] : <f16> to tensor<32x256x!tt.ptr<f16>>
    %132 = tt.addptr %129, %36 : tensor<32x256x!tt.ptr<f16>>, tensor<32x256xi32>
    %133 = arith.index_cast %2 : i32 to index
    %c32_30 = arith.constant 32 : index
    %134 = arith.addi %c32_30, %133 : index
    %c256_31 = arith.constant 256 : index
    %c256_32 = arith.constant 256 : index
    %135 = arith.minsi %134, %c256_32 : index
    %136 = arith.maxsi %135, %133 : index
    %137 = arith.subi %136, %133 : index
    %138 = arith.index_cast %26 : i32 to index
    %c256_33 = arith.constant 256 : index
    %139 = arith.addi %c256_33, %138 : index
    %c512_34 = arith.constant 512 : index
    %c512_35 = arith.constant 512 : index
    %140 = arith.minsi %139, %c512_35 : index
    %141 = arith.maxsi %140, %138 : index
    %142 = arith.subi %141, %138 : index
    %c32_36 = arith.constant 32 : index
    %143 = arith.minsi %137, %c32_36 : index
    %c256_37 = arith.constant 256 : index
    %144 = arith.minsi %c256_37, %142 : index
    "tts.store"(%131, %128, %143, %144) <{static_mask_dims = array<i64: -9223372036854775808, -9223372036854775808>}> : (tensor<32x256x!tt.ptr<f16>>, tensor<32x256xf16>, index, index) -> ()
    tt.return
  }
}

