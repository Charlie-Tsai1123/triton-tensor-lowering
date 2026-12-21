module {
  tt.func public @awq_dequantize_kernel(%arg0: !tt.ptr<i32> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 256, 64>, tts.parent_shape = array<i64: 16384>, tts.parent_strides = array<i64: 1>}, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 8, 512>, tts.parent_shape = array<i64: 4096>, tts.parent_strides = array<i64: 1>}, %arg2: !tt.ptr<i32> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 8, 64>, tts.parent_shape = array<i64: 512>, tts.parent_strides = array<i64: 1>}, %arg3: i32 {tt.divisibility = 16 : i32}, %arg4: !tt.ptr<f16> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 256, 512>, tts.parent_shape = array<i64: 131072>, tts.parent_strides = array<i64: 1>}, %arg5: i32 {tt.divisibility = 16 : i32}, %arg6: i32 {tt.divisibility = 16 : i32}) attributes {noinline = false, tts.assume_disjoint_args, tts.grid = array<i64: 8, 8, 1>} {
    %cst = arith.constant dense<512> : tensor<64xi32>
    %cst_0 = arith.constant dense<512> : tensor<32x1xi32>
    %c512_i32 = arith.constant 512 : i32
    %cst_1 = arith.constant dense<64> : tensor<8xi32>
    %cst_2 = arith.constant dense<256> : tensor<32xi32>
    %cst_3 = arith.constant dense<64> : tensor<32x1xi32>
    %c32_i32 = arith.constant 32 : i32
    %c64_i32 = arith.constant 64 : i32
    %cst_4 = arith.constant dense<0.000000e+00> : tensor<1x64xf16>
    %cst_5 = arith.constant dense<0> : tensor<1x8xi32>
    %cst_6 = arith.constant dense<0> : tensor<32x8xi32>
    %cst_7 = arith.constant dense<15> : tensor<32x64xi32>
    %cst_8 = arith.constant dense<4> : tensor<8xi32>
    %cst_9 = arith.constant dense<4> : tensor<2xi32>
    %c8_i32 = arith.constant 8 : i32
    %0 = tt.get_program_id x : i32
    %1 = tt.get_program_id y : i32
    %2 = arith.muli %1, %c32_i32 : i32
    %3 = arith.index_cast %2 : i32 to index
    %4 = arith.index_cast %2 : i32 to index
    %5 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32>
    %6 = tt.splat %2 : i32 -> tensor<32xi32>
    %7 = arith.addi %6, %5 : tensor<32xi32>
    %8 = arith.muli %0, %c8_i32 : i32
    %9 = arith.index_cast %8 : i32 to index
    %10 = arith.index_cast %8 : i32 to index
    %11 = tt.make_range {end = 8 : i32, start = 0 : i32} : tensor<8xi32>
    %12 = tt.splat %8 : i32 -> tensor<8xi32>
    %13 = arith.addi %12, %11 : tensor<8xi32>
    %14 = tt.expand_dims %7 {axis = 1 : i32} : tensor<32xi32> -> tensor<32x1xi32>
    %15 = arith.muli %14, %cst_3 : tensor<32x1xi32>
    %16 = tt.expand_dims %13 {axis = 0 : i32} : tensor<8xi32> -> tensor<1x8xi32>
    %17 = tt.broadcast %15 : tensor<32x1xi32> -> tensor<32x8xi32>
    %18 = tt.broadcast %16 : tensor<1x8xi32> -> tensor<32x8xi32>
    %19 = arith.addi %17, %18 : tensor<32x8xi32>
    %20 = arith.cmpi slt, %7, %cst_2 : tensor<32xi32>
    %21 = arith.cmpi slt, %13, %cst_1 : tensor<8xi32>
    %22 = tt.expand_dims %20 {axis = 1 : i32} : tensor<32xi1> -> tensor<32x1xi1>
    %23 = tt.expand_dims %21 {axis = 0 : i32} : tensor<8xi1> -> tensor<1x8xi1>
    %24 = tt.broadcast %22 : tensor<32x1xi1> -> tensor<32x8xi1>
    %25 = tt.broadcast %23 : tensor<1x8xi1> -> tensor<32x8xi1>
    %26 = arith.andi %24, %25 : tensor<32x8xi1>
    %27 = arith.muli %0, %c64_i32 : i32
    %28 = arith.index_cast %27 : i32 to index
    %29 = arith.index_cast %27 : i32 to index
    %30 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32>
    %31 = tt.splat %27 : i32 -> tensor<64xi32>
    %32 = arith.addi %31, %30 : tensor<64xi32>
    %33 = arith.muli %14, %cst_0 : tensor<32x1xi32>
    %34 = tt.expand_dims %32 {axis = 0 : i32} : tensor<64xi32> -> tensor<1x64xi32>
    %35 = tt.broadcast %33 : tensor<32x1xi32> -> tensor<32x64xi32>
    %36 = tt.broadcast %34 : tensor<1x64xi32> -> tensor<32x64xi32>
    %37 = arith.addi %35, %36 : tensor<32x64xi32>
    %38 = arith.cmpi slt, %32, %cst : tensor<64xi32>
    %39 = tt.expand_dims %38 {axis = 0 : i32} : tensor<64xi1> -> tensor<1x64xi1>
    %40 = tt.broadcast %22 : tensor<32x1xi1> -> tensor<32x64xi1>
    %41 = tt.broadcast %39 : tensor<1x64xi1> -> tensor<32x64xi1>
    %42 = arith.andi %40, %41 : tensor<32x64xi1>
    %43 = tt.splat %arg0 : !tt.ptr<i32> -> tensor<32x8x!tt.ptr<i32>>
    %c64 = arith.constant 64 : index
    %c64_10 = arith.constant 64 : index
    %44 = arith.muli %4, %c64_10 : index
    %45 = tts.make_tptr %arg0 to sizes: [32, 8], strides: [%c64, 1], offsets: [%44, %10], shape: [0, 0], order: [] : <i32> to tensor<32x8x!tt.ptr<i32>>
    %46 = tt.addptr %43, %19 : tensor<32x8x!tt.ptr<i32>>, tensor<32x8xi32>
    %47 = arith.index_cast %2 : i32 to index
    %c32 = arith.constant 32 : index
    %48 = arith.addi %c32, %47 : index
    %c256 = arith.constant 256 : index
    %c256_11 = arith.constant 256 : index
    %49 = arith.minsi %48, %c256_11 : index
    %50 = arith.maxsi %49, %47 : index
    %51 = arith.subi %50, %47 : index
    %52 = arith.index_cast %8 : i32 to index
    %c8 = arith.constant 8 : index
    %53 = arith.addi %c8, %52 : index
    %c64_12 = arith.constant 64 : index
    %c64_13 = arith.constant 64 : index
    %54 = arith.minsi %53, %c64_13 : index
    %55 = arith.maxsi %54, %52 : index
    %56 = arith.subi %55, %52 : index
    %c32_14 = arith.constant 32 : index
    %57 = arith.minsi %51, %c32_14 : index
    %c8_15 = arith.constant 8 : index
    %58 = arith.minsi %c8_15, %56 : index
    %c0_i32 = arith.constant 0 : i32
    %59 = "tts.load"(%45, %57, %58, %c0_i32) <{operandSegmentSizes = array<i32: 1, 2, 1>, static_mask_dims = array<i64: -9223372036854775808, -9223372036854775808>}> : (tensor<32x8x!tt.ptr<i32>>, index, index, i32) -> tensor<32x8xi32>
    %60 = tt.join %59, %59 : tensor<32x8xi32> -> tensor<32x8x2xi32>
    %61 = tt.reshape %60 : tensor<32x8x2xi32> -> tensor<32x16xi32>
    %62 = tt.join %61, %61 : tensor<32x16xi32> -> tensor<32x16x2xi32>
    %63 = tt.reshape %62 : tensor<32x16x2xi32> -> tensor<32x32xi32>
    %64 = tt.join %63, %63 : tensor<32x32xi32> -> tensor<32x32x2xi32>
    %65 = tt.reshape %64 : tensor<32x32x2xi32> -> tensor<32x64xi32>
    %66 = tt.make_range {end = 2 : i32, start = 0 : i32} : tensor<2xi32>
    %67 = arith.muli %66, %cst_9 : tensor<2xi32>
    %68 = tt.expand_dims %67 {axis = 0 : i32} : tensor<2xi32> -> tensor<1x2xi32>
    %69 = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
    %70 = tt.expand_dims %69 {axis = 1 : i32} : tensor<4xi32> -> tensor<4x1xi32>
    %71 = tt.broadcast %68 : tensor<1x2xi32> -> tensor<4x2xi32>
    %72 = tt.broadcast %70 : tensor<4x1xi32> -> tensor<4x2xi32>
    %73 = arith.addi %71, %72 : tensor<4x2xi32>
    %74 = tt.reshape %73 : tensor<4x2xi32> -> tensor<8xi32>
    %75 = arith.muli %74, %cst_8 : tensor<8xi32>
    %76 = tt.expand_dims %75 {axis = 0 : i32} : tensor<8xi32> -> tensor<1x8xi32>
    %77 = tt.broadcast %76 : tensor<1x8xi32> -> tensor<256x8xi32>
    %78 = tt.reshape %77 : tensor<256x8xi32> -> tensor<32x64xi32>
    %79 = arith.shrsi %65, %78 : tensor<32x64xi32>
    %80 = arith.andi %79, %cst_7 : tensor<32x64xi32>
    %81 = arith.divsi %2, %c32_i32 : i32
    %82 = arith.muli %81, %c64_i32 : i32
    %83 = arith.index_cast %82 : i32 to index
    %84 = tt.splat %82 : i32 -> tensor<1x8xi32>
    %85 = arith.addi %84, %16 : tensor<1x8xi32>
    %86 = arith.cmpi slt, %81, %c8_i32 : i32
    %87 = tt.splat %86 : i1 -> tensor<1x8xi1>
    %88 = arith.andi %87, %23 : tensor<1x8xi1>
    %89 = tt.splat %arg2 : !tt.ptr<i32> -> tensor<1x8x!tt.ptr<i32>>
    %90 = tts.make_tptr %arg2 to sizes: [1, 8], strides: [0, 1], offsets: [%83, %9], shape: [0, 0], order: [] : <i32> to tensor<1x8x!tt.ptr<i32>>
    %91 = tt.addptr %89, %85 : tensor<1x8x!tt.ptr<i32>>, tensor<1x8xi32>
    %92 = arith.index_cast %8 : i32 to index
    %c8_16 = arith.constant 8 : index
    %93 = arith.addi %c8_16, %92 : index
    %c64_17 = arith.constant 64 : index
    %c64_18 = arith.constant 64 : index
    %94 = arith.minsi %93, %c64_18 : index
    %95 = arith.maxsi %94, %92 : index
    %96 = arith.subi %95, %92 : index
    %c1 = arith.constant 1 : index
    %c0 = arith.constant 0 : index
    %97 = arith.select %86, %c1, %c0 : index
    %c0_19 = arith.constant 0 : index
    %98 = arith.select %86, %96, %c0_19 : index
    %c0_i32_20 = arith.constant 0 : i32
    %99 = "tts.load"(%90, %97, %98, %c0_i32_20) <{operandSegmentSizes = array<i32: 1, 2, 1>, static_mask_dims = array<i64: -9223372036854775808, -9223372036854775808>}> : (tensor<1x8x!tt.ptr<i32>>, index, index, i32) -> tensor<1x8xi32>
    %100 = tt.join %99, %99 : tensor<1x8xi32> -> tensor<1x8x2xi32>
    %101 = tt.reshape %100 : tensor<1x8x2xi32> -> tensor<1x16xi32>
    %102 = tt.join %101, %101 : tensor<1x16xi32> -> tensor<1x16x2xi32>
    %103 = tt.reshape %102 : tensor<1x16x2xi32> -> tensor<1x32xi32>
    %104 = tt.join %103, %103 : tensor<1x32xi32> -> tensor<1x32x2xi32>
    %105 = tt.reshape %104 : tensor<1x32x2xi32> -> tensor<1x64xi32>
    %106 = tt.broadcast %105 : tensor<1x64xi32> -> tensor<32x64xi32>
    %107 = arith.shrsi %106, %78 : tensor<32x64xi32>
    %108 = arith.andi %107, %cst_7 : tensor<32x64xi32>
    %109 = arith.muli %81, %c512_i32 : i32
    %110 = arith.index_cast %109 : i32 to index
    %111 = tt.splat %109 : i32 -> tensor<1x64xi32>
    %112 = arith.addi %111, %34 : tensor<1x64xi32>
    %113 = tt.splat %86 : i1 -> tensor<1x64xi1>
    %114 = arith.andi %113, %39 : tensor<1x64xi1>
    %115 = tt.splat %arg1 : !tt.ptr<f16> -> tensor<1x64x!tt.ptr<f16>>
    %116 = tts.make_tptr %arg1 to sizes: [1, 64], strides: [0, 1], offsets: [%110, %29], shape: [0, 0], order: [] : <f16> to tensor<1x64x!tt.ptr<f16>>
    %117 = tt.addptr %115, %112 : tensor<1x64x!tt.ptr<f16>>, tensor<1x64xi32>
    %118 = arith.index_cast %27 : i32 to index
    %c64_21 = arith.constant 64 : index
    %119 = arith.addi %c64_21, %118 : index
    %c512 = arith.constant 512 : index
    %c512_22 = arith.constant 512 : index
    %120 = arith.minsi %119, %c512_22 : index
    %121 = arith.maxsi %120, %118 : index
    %122 = arith.subi %121, %118 : index
    %c1_23 = arith.constant 1 : index
    %c0_24 = arith.constant 0 : index
    %123 = arith.select %86, %c1_23, %c0_24 : index
    %c0_25 = arith.constant 0 : index
    %124 = arith.select %86, %122, %c0_25 : index
    %cst_26 = arith.constant 0.000000e+00 : f16
    %125 = "tts.load"(%116, %123, %124, %cst_26) <{operandSegmentSizes = array<i32: 1, 2, 1>, static_mask_dims = array<i64: -9223372036854775808, -9223372036854775808>}> : (tensor<1x64x!tt.ptr<f16>>, index, index, f16) -> tensor<1x64xf16>
    %126 = tt.broadcast %125 : tensor<1x64xf16> -> tensor<32x64xf16>
    %127 = arith.subi %80, %108 : tensor<32x64xi32>
    %128 = arith.sitofp %127 : tensor<32x64xi32> to tensor<32x64xf16>
    %129 = arith.mulf %128, %126 : tensor<32x64xf16>
    %130 = tt.splat %arg4 : !tt.ptr<f16> -> tensor<32x64x!tt.ptr<f16>>
    %c512_27 = arith.constant 512 : index
    %c512_28 = arith.constant 512 : index
    %131 = arith.muli %3, %c512_28 : index
    %132 = tts.make_tptr %arg4 to sizes: [32, 64], strides: [%c512_27, 1], offsets: [%131, %28], shape: [0, 0], order: [] : <f16> to tensor<32x64x!tt.ptr<f16>>
    %133 = tt.addptr %130, %37 : tensor<32x64x!tt.ptr<f16>>, tensor<32x64xi32>
    %134 = arith.index_cast %2 : i32 to index
    %c32_29 = arith.constant 32 : index
    %135 = arith.addi %c32_29, %134 : index
    %c256_30 = arith.constant 256 : index
    %c256_31 = arith.constant 256 : index
    %136 = arith.minsi %135, %c256_31 : index
    %137 = arith.maxsi %136, %134 : index
    %138 = arith.subi %137, %134 : index
    %139 = arith.index_cast %27 : i32 to index
    %c64_32 = arith.constant 64 : index
    %140 = arith.addi %c64_32, %139 : index
    %c512_33 = arith.constant 512 : index
    %c512_34 = arith.constant 512 : index
    %141 = arith.minsi %140, %c512_34 : index
    %142 = arith.maxsi %141, %139 : index
    %143 = arith.subi %142, %139 : index
    %c32_35 = arith.constant 32 : index
    %144 = arith.minsi %138, %c32_35 : index
    %c64_36 = arith.constant 64 : index
    %145 = arith.minsi %c64_36, %143 : index
    "tts.store"(%132, %129, %144, %145) <{static_mask_dims = array<i64: -9223372036854775808, -9223372036854775808>}> : (tensor<32x64x!tt.ptr<f16>>, tensor<32x64xf16>, index, index) -> ()
    tt.return
  }
}

