module {
  tt.func public @scaled_mm_kernel(%arg0: !tt.ptr<i8> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 512, 256>, tts.parent_shape = array<i64: 131072>, tts.parent_strides = array<i64: 1>}, %arg1: !tt.ptr<i8> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 256, 1024>, tts.parent_shape = array<i64: 262144>, tts.parent_strides = array<i64: 1>}, %arg2: !tt.ptr<f32> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 512>, tts.parent_shape = array<i64: 512>, tts.parent_strides = array<i64: 1>}, %arg3: !tt.ptr<f32> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 1024>, tts.parent_shape = array<i64: 1024>, tts.parent_strides = array<i64: 1>}, %arg4: !tt.ptr<f32> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 512, 1024>, tts.parent_shape = array<i64: 524288>, tts.parent_strides = array<i64: 1>}, %arg5: !tt.ptr<f32> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 1024>, tts.parent_shape = array<i64: 1024>, tts.parent_strides = array<i64: 1>}, %arg6: i32 {tt.divisibility = 16 : i32}, %arg7: i32 {tt.divisibility = 16 : i32}, %arg8: i32 {tt.divisibility = 16 : i32}, %arg9: i32 {tt.divisibility = 16 : i32}, %arg10: i32 {tt.divisibility = 16 : i32}, %arg11: i32 {tt.divisibility = 16 : i32}) attributes {noinline = false, tts.assume_disjoint_args, tts.grid = array<i64: 128, 1, 1>} {
    %cst = arith.constant dense<1024> : tensor<1x64xi32>
    %cst_0 = arith.constant dense<512> : tensor<64x1xi32>
    %cst_1 = arith.constant dense<1024> : tensor<64x1xi32>
    %cst_2 = arith.constant dense<32768> : tensor<32x64xi32>
    %cst_3 = arith.constant dense<256> : tensor<32xi32>
    %c8_i32 = arith.constant 8 : i32
    %cst_4 = arith.constant dense<1024> : tensor<32x1xi32>
    %cst_5 = arith.constant dense<256> : tensor<64x1xi32>
    %cst_6 = arith.constant dense<1024> : tensor<64xi32>
    %cst_7 = arith.constant dense<512> : tensor<64xi32>
    %c16_i32 = arith.constant 16 : i32
    %c64_i32 = arith.constant 64 : i32
    %cst_8 = arith.constant dense<32> : tensor<32xi32>
    %cst_9 = arith.constant dense<32> : tensor<64x32xi32>
    %c0_i64 = arith.constant 0 : i64
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %cst_10 = arith.constant dense<0> : tensor<64x64xi32>
    %c0 = arith.constant 0 : index
    %c0_11 = arith.constant 0 : index
    %c0_12 = arith.constant 0 : index
    %c0_13 = arith.constant 0 : index
    %0 = builtin.unrealized_conversion_cast to !tt.ptr<none>
    %1 = tt.get_program_id x : i32
    %2 = arith.divsi %1, %c16_i32 : i32
    %3 = arith.remsi %1, %c16_i32 : i32
    %4 = arith.muli %2, %c64_i32 : i32
    %5 = arith.index_cast %4 : i32 to index
    %6 = arith.index_cast %4 : i32 to index
    %7 = arith.index_cast %4 : i32 to index
    %8 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32>
    %9 = tt.splat %4 : i32 -> tensor<64xi32>
    %10 = arith.addi %9, %8 : tensor<64xi32>
    %11 = arith.cmpi slt, %10, %cst_7 : tensor<64xi32>
    %12 = arith.muli %3, %c64_i32 : i32
    %13 = arith.index_cast %12 : i32 to index
    %14 = arith.index_cast %12 : i32 to index
    %15 = arith.index_cast %12 : i32 to index
    %16 = arith.index_cast %12 : i32 to index
    %17 = tt.splat %12 : i32 -> tensor<64xi32>
    %18 = arith.addi %17, %8 : tensor<64xi32>
    %19 = arith.cmpi slt, %18, %cst_6 : tensor<64xi32>
    %20 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32>
    %c0_14 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %21 = builtin.unrealized_conversion_cast to !tt.ptr<none>
    %22 = tt.expand_dims %10 {axis = 1 : i32} : tensor<64xi32> -> tensor<64x1xi32>
    %23 = arith.muli %22, %cst_5 : tensor<64x1xi32>
    %24 = tt.expand_dims %20 {axis = 0 : i32} : tensor<32xi32> -> tensor<1x32xi32>
    %25 = tt.broadcast %23 : tensor<64x1xi32> -> tensor<64x32xi32>
    %26 = tt.broadcast %24 : tensor<1x32xi32> -> tensor<64x32xi32>
    %27 = arith.addi %25, %26 : tensor<64x32xi32>
    %28 = tt.expand_dims %20 {axis = 1 : i32} : tensor<32xi32> -> tensor<32x1xi32>
    %29 = arith.muli %28, %cst_4 : tensor<32x1xi32>
    %30 = tt.expand_dims %18 {axis = 0 : i32} : tensor<64xi32> -> tensor<1x64xi32>
    %31 = tt.broadcast %29 : tensor<32x1xi32> -> tensor<32x64xi32>
    %32 = tt.broadcast %30 : tensor<1x64xi32> -> tensor<32x64xi32>
    %33 = arith.addi %31, %32 : tensor<32x64xi32>
    %34 = tt.splat %arg0 : !tt.ptr<i8> -> tensor<64x32x!tt.ptr<i8>>
    %c256 = arith.constant 256 : index
    %c256_15 = arith.constant 256 : index
    %35 = arith.muli %7, %c256_15 : index
    %36 = tts.make_tptr %arg0 to sizes: [64, 32], strides: [%c256, 1], offsets: [%35, 0], shape: [0, 0], order: [] : <i8> to tensor<64x32x!tt.ptr<i8>>
    %37 = tt.addptr %34, %27 : tensor<64x32x!tt.ptr<i8>>, tensor<64x32xi32>
    %c0_16 = arith.constant 0 : index
    %c1_17 = arith.constant 1 : index
    %38 = tt.splat %arg1 : !tt.ptr<i8> -> tensor<32x64x!tt.ptr<i8>>
    %c1024 = arith.constant 1024 : index
    %39 = tts.make_tptr %arg1 to sizes: [32, 64], strides: [%c1024, 1], offsets: [0, %16], shape: [0, 0], order: [] : <i8> to tensor<32x64x!tt.ptr<i8>>
    %40 = tt.addptr %38, %33 : tensor<32x64x!tt.ptr<i8>>, tensor<32x64xi32>
    %c0_18 = arith.constant 0 : index
    %c1_19 = arith.constant 1 : index
    %41 = tt.splat %arg2 : !tt.ptr<f32> -> tensor<64x!tt.ptr<f32>>
    %42 = tts.make_tptr %arg2 to sizes: [64], strides: [1], offsets: [%6], shape: [0], order: [] : <f32> to tensor<64x!tt.ptr<f32>>
    %43 = tt.addptr %41, %10 : tensor<64x!tt.ptr<f32>>, tensor<64xi32>
    %44 = tt.splat %arg3 : !tt.ptr<f32> -> tensor<64x!tt.ptr<f32>>
    %45 = tts.make_tptr %arg3 to sizes: [64], strides: [1], offsets: [%15], shape: [0], order: [] : <f32> to tensor<64x!tt.ptr<f32>>
    %46 = tt.addptr %44, %18 : tensor<64x!tt.ptr<f32>>, tensor<64xi32>
    %47 = tt.expand_dims %11 {axis = 1 : i32} : tensor<64xi1> -> tensor<64x1xi1>
    %48 = tt.broadcast %47 : tensor<64x1xi1> -> tensor<64x32xi1>
    %49 = tt.expand_dims %19 {axis = 0 : i32} : tensor<64xi1> -> tensor<1x64xi1>
    %50 = tt.broadcast %49 : tensor<1x64xi1> -> tensor<32x64xi1>
    %51:22 = scf.for %arg12 = %c0_i32 to %c8_i32 step %c1_i32 iter_args(%arg13 = %cst_10, %arg14 = %c0, %arg15 = %c0_11, %arg16 = %c0_12, %arg17 = %c0_13, %arg18 = %0, %arg19 = %20, %arg20 = %c0_14, %arg21 = %c1, %arg22 = %21, %arg23 = %36, %arg24 = %35, %arg25 = %c0_16, %arg26 = %c256, %arg27 = %c1_17, %arg28 = %arg0, %arg29 = %39, %arg30 = %c0_18, %arg31 = %16, %arg32 = %c1024, %arg33 = %c1_19, %arg34 = %arg1) -> (tensor<64x64xi32>, index, index, index, index, !tt.ptr<none>, tensor<32xi32>, index, index, !tt.ptr<none>, tensor<64x32x!tt.ptr<i8>>, index, index, index, index, !tt.ptr<i8>, tensor<32x64x!tt.ptr<i8>>, index, index, index, index, !tt.ptr<i8>)  : i32 {
      %103 = tts.make_tptr %arg1 to sizes: [32, 64], strides: [%arg32, %arg33], offsets: [%arg30, %arg31], shape: [0, 0], order: [] : <i8> to tensor<32x64x!tt.ptr<i8>>
      %104 = tts.make_tptr %arg0 to sizes: [64, 32], strides: [%arg26, %arg27], offsets: [%arg24, %arg25], shape: [0, 0], order: [] : <i8> to tensor<64x32x!tt.ptr<i8>>
      %105 = arith.cmpi slt, %arg19, %cst_3 : tensor<32xi32>
      %106 = tt.expand_dims %105 {axis = 0 : i32} : tensor<32xi1> -> tensor<1x32xi1>
      %107 = tt.broadcast %106 : tensor<1x32xi1> -> tensor<64x32xi1>
      %108 = arith.andi %48, %107 : tensor<64x32xi1>
      %109 = arith.index_cast %4 : i32 to index
      %c64_35 = arith.constant 64 : index
      %110 = arith.addi %c64_35, %109 : index
      %c512_36 = arith.constant 512 : index
      %c512_37 = arith.constant 512 : index
      %111 = arith.minsi %110, %c512_37 : index
      %112 = arith.maxsi %111, %109 : index
      %113 = arith.subi %112, %109 : index
      %c32 = arith.constant 32 : index
      %114 = arith.addi %arg20, %c32 : index
      %c256_38 = arith.constant 256 : index
      %c256_39 = arith.constant 256 : index
      %115 = arith.minsi %114, %c256_39 : index
      %116 = arith.maxsi %115, %arg20 : index
      %117 = arith.subi %116, %arg20 : index
      %c64_40 = arith.constant 64 : index
      %118 = arith.minsi %113, %c64_40 : index
      %c32_41 = arith.constant 32 : index
      %119 = arith.minsi %c32_41, %117 : index
      %120 = "tts.load"(%104, %118, %119) <{operandSegmentSizes = array<i32: 1, 2, 0>, static_mask_dims = array<i64: -9223372036854775808, -9223372036854775808>}> : (tensor<64x32x!tt.ptr<i8>>, index, index) -> tensor<64x32xi8>
      %121 = tt.expand_dims %105 {axis = 1 : i32} : tensor<32xi1> -> tensor<32x1xi1>
      %122 = tt.broadcast %121 : tensor<32x1xi1> -> tensor<32x64xi1>
      %123 = arith.andi %122, %50 : tensor<32x64xi1>
      %c32_42 = arith.constant 32 : index
      %124 = arith.addi %arg20, %c32_42 : index
      %c256_43 = arith.constant 256 : index
      %c256_44 = arith.constant 256 : index
      %125 = arith.minsi %124, %c256_44 : index
      %126 = arith.maxsi %125, %arg20 : index
      %127 = arith.subi %126, %arg20 : index
      %128 = arith.index_cast %12 : i32 to index
      %c64_45 = arith.constant 64 : index
      %129 = arith.addi %c64_45, %128 : index
      %c1024_46 = arith.constant 1024 : index
      %c1024_47 = arith.constant 1024 : index
      %130 = arith.minsi %129, %c1024_47 : index
      %131 = arith.maxsi %130, %128 : index
      %132 = arith.subi %131, %128 : index
      %c32_48 = arith.constant 32 : index
      %133 = arith.minsi %127, %c32_48 : index
      %c64_49 = arith.constant 64 : index
      %134 = arith.minsi %c64_49, %132 : index
      %135 = "tts.load"(%103, %133, %134) <{operandSegmentSizes = array<i32: 1, 2, 0>, static_mask_dims = array<i64: -9223372036854775808, -9223372036854775808>}> : (tensor<32x64x!tt.ptr<i8>>, index, index) -> tensor<32x64xi8>
      %136 = tt.dot %120, %135, %arg13, inputPrecision = tf32 : tensor<64x32xi8> * tensor<32x64xi8> -> tensor<64x64xi32>
      %structured, %offsets:2, %strides:2, %src = "tts.get_structured_state"(%136) <{resultSegmentSizes = array<i32: 1, 2, 2, 1>}> : (tensor<64x64xi32>) -> (tensor<64x64xi32>, index, index, index, index, !tt.ptr<none>)
      %137 = arith.addi %arg19, %cst_8 : tensor<32xi32>
      %c32_50 = arith.constant 32 : index
      %138 = arith.addi %arg20, %c32_50 : index
      %139 = builtin.unrealized_conversion_cast to !tt.ptr<none>
      %c32_51 = arith.constant 32 : index
      %140 = arith.addi %arg24, %c32_51 : index
      %141 = tts.make_tptr %arg0 to sizes: [64, 32], strides: [%arg26, %arg27], offsets: [%140, %arg25], shape: [0, 0], order: [] : <i8> to tensor<64x32x!tt.ptr<i8>>
      %142 = tt.addptr %arg23, %cst_9 : tensor<64x32x!tt.ptr<i8>>, tensor<64x32xi32>
      %c32768 = arith.constant 32768 : index
      %143 = arith.addi %arg30, %c32768 : index
      %144 = tts.make_tptr %arg1 to sizes: [32, 64], strides: [%arg32, %arg33], offsets: [%143, %arg31], shape: [0, 0], order: [] : <i8> to tensor<32x64x!tt.ptr<i8>>
      %145 = tt.addptr %arg29, %cst_2 : tensor<32x64x!tt.ptr<i8>>, tensor<32x64xi32>
      scf.yield %136, %offsets#0, %offsets#1, %strides#0, %strides#1, %src, %137, %138, %arg21, %139, %141, %140, %arg25, %arg26, %arg27, %arg0, %144, %143, %arg31, %arg32, %arg33, %arg1 : tensor<64x64xi32>, index, index, index, index, !tt.ptr<none>, tensor<32xi32>, index, index, !tt.ptr<none>, tensor<64x32x!tt.ptr<i8>>, index, index, index, index, !tt.ptr<i8>, tensor<32x64x!tt.ptr<i8>>, index, index, index, index, !tt.ptr<i8>
    }
    %52 = tts.make_tptr %arg1 to sizes: [32, 64], strides: [%51#19, %51#20], offsets: [%51#17, %51#18], shape: [0, 0], order: [] : <i8> to tensor<32x64x!tt.ptr<i8>>
    %53 = tts.make_tptr %arg0 to sizes: [64, 32], strides: [%51#13, %51#14], offsets: [%51#11, %51#12], shape: [0, 0], order: [] : <i8> to tensor<64x32x!tt.ptr<i8>>
    %54 = arith.index_cast %4 : i32 to index
    %c64 = arith.constant 64 : index
    %55 = arith.addi %c64, %54 : index
    %c512 = arith.constant 512 : index
    %c512_20 = arith.constant 512 : index
    %56 = arith.minsi %55, %c512_20 : index
    %57 = arith.maxsi %56, %54 : index
    %58 = arith.subi %57, %54 : index
    %59 = "tts.load"(%42, %58) <{operandSegmentSizes = array<i32: 1, 1, 0>, static_mask_dims = array<i64: -9223372036854775808>}> : (tensor<64x!tt.ptr<f32>>, index) -> tensor<64xf32>
    %60 = tt.expand_dims %59 {axis = 1 : i32} : tensor<64xf32> -> tensor<64x1xf32>
    %61 = arith.sitofp %51#0 : tensor<64x64xi32> to tensor<64x64xf32>
    %62 = tt.broadcast %60 : tensor<64x1xf32> -> tensor<64x64xf32>
    %63 = arith.mulf %62, %61 : tensor<64x64xf32>
    %64 = arith.index_cast %12 : i32 to index
    %c64_21 = arith.constant 64 : index
    %65 = arith.addi %c64_21, %64 : index
    %c1024_22 = arith.constant 1024 : index
    %c1024_23 = arith.constant 1024 : index
    %66 = arith.minsi %65, %c1024_23 : index
    %67 = arith.maxsi %66, %64 : index
    %68 = arith.subi %67, %64 : index
    %69 = "tts.load"(%45, %68) <{operandSegmentSizes = array<i32: 1, 1, 0>, static_mask_dims = array<i64: -9223372036854775808>}> : (tensor<64x!tt.ptr<f32>>, index) -> tensor<64xf32>
    %70 = tt.expand_dims %69 {axis = 1 : i32} : tensor<64xf32> -> tensor<64x1xf32>
    %71 = tt.trans %70 {order = array<i32: 1, 0>} : tensor<64x1xf32> -> tensor<1x64xf32>
    %72 = tt.broadcast %71 : tensor<1x64xf32> -> tensor<64x64xf32>
    %73 = arith.mulf %72, %63 : tensor<64x64xf32>
    %74 = tt.ptr_to_int %arg5 : !tt.ptr<f32> -> i64
    %75 = arith.cmpi ne, %74, %c0_i64 : i64
    %76 = scf.if %75 -> (tensor<64x64xf32>) {
      %103 = tt.splat %arg5 : !tt.ptr<f32> -> tensor<64x!tt.ptr<f32>>
      %104 = tts.make_tptr %arg5 to sizes: [64], strides: [1], offsets: [%14], shape: [0], order: [] : <f32> to tensor<64x!tt.ptr<f32>>
      %105 = tt.addptr %103, %18 : tensor<64x!tt.ptr<f32>>, tensor<64xi32>
      %106 = arith.index_cast %12 : i32 to index
      %c64_35 = arith.constant 64 : index
      %107 = arith.addi %c64_35, %106 : index
      %c1024_36 = arith.constant 1024 : index
      %c1024_37 = arith.constant 1024 : index
      %108 = arith.minsi %107, %c1024_37 : index
      %109 = arith.maxsi %108, %106 : index
      %110 = arith.subi %109, %106 : index
      %111 = "tts.load"(%104, %110) <{operandSegmentSizes = array<i32: 1, 1, 0>, static_mask_dims = array<i64: -9223372036854775808>}> : (tensor<64x!tt.ptr<f32>>, index) -> tensor<64xf32>
      %112 = tt.expand_dims %111 {axis = 0 : i32} : tensor<64xf32> -> tensor<1x64xf32>
      %113 = tt.broadcast %112 : tensor<1x64xf32> -> tensor<64x64xf32>
      %114 = arith.addf %73, %113 : tensor<64x64xf32>
      scf.yield %114 : tensor<64x64xf32>
    } else {
      scf.yield %73 : tensor<64x64xf32>
    }
    %77 = arith.muli %22, %cst_1 : tensor<64x1xi32>
    %78 = tt.splat %arg4 : !tt.ptr<f32> -> tensor<64x1x!tt.ptr<f32>>
    %c1024_24 = arith.constant 1024 : index
    %c1024_25 = arith.constant 1024 : index
    %79 = arith.muli %5, %c1024_25 : index
    %80 = tts.make_tptr %arg4 to sizes: [64, 1], strides: [%c1024_24, 0], offsets: [%79, 0], shape: [0, 0], order: [] : <f32> to tensor<64x1x!tt.ptr<f32>>
    %81 = tt.addptr %78, %77 : tensor<64x1x!tt.ptr<f32>>, tensor<64x1xi32>
    %82 = tt.broadcast %81 : tensor<64x1x!tt.ptr<f32>> -> tensor<64x64x!tt.ptr<f32>>
    %83 = tt.broadcast %30 : tensor<1x64xi32> -> tensor<64x64xi32>
    %84 = tts.make_tptr %arg4 to sizes: [64, 64], strides: [%c1024_24, 1], offsets: [%79, %13], shape: [0, 0], order: [] : <f32> to tensor<64x64x!tt.ptr<f32>>
    %85 = tt.addptr %82, %83 : tensor<64x64x!tt.ptr<f32>>, tensor<64x64xi32>
    %86 = arith.cmpi slt, %22, %cst_0 : tensor<64x1xi32>
    %87 = arith.cmpi slt, %30, %cst : tensor<1x64xi32>
    %88 = tt.broadcast %86 : tensor<64x1xi1> -> tensor<64x64xi1>
    %89 = tt.broadcast %87 : tensor<1x64xi1> -> tensor<64x64xi1>
    %90 = arith.andi %88, %89 : tensor<64x64xi1>
    %collapsed = tensor.collapse_shape %86 [[0, 1]] : tensor<64x1xi1> into tensor<64xi1>
    %91 = arith.index_cast %4 : i32 to index
    %c64_26 = arith.constant 64 : index
    %92 = arith.addi %c64_26, %91 : index
    %c512_27 = arith.constant 512 : index
    %c512_28 = arith.constant 512 : index
    %93 = arith.minsi %92, %c512_28 : index
    %94 = arith.maxsi %93, %91 : index
    %95 = arith.subi %94, %91 : index
    %collapsed_29 = tensor.collapse_shape %87 [[0, 1]] : tensor<1x64xi1> into tensor<64xi1>
    %96 = arith.index_cast %12 : i32 to index
    %c64_30 = arith.constant 64 : index
    %97 = arith.addi %c64_30, %96 : index
    %c1024_31 = arith.constant 1024 : index
    %c1024_32 = arith.constant 1024 : index
    %98 = arith.minsi %97, %c1024_32 : index
    %99 = arith.maxsi %98, %96 : index
    %100 = arith.subi %99, %96 : index
    %c64_33 = arith.constant 64 : index
    %101 = arith.minsi %95, %c64_33 : index
    %c64_34 = arith.constant 64 : index
    %102 = arith.minsi %c64_34, %100 : index
    "tts.store"(%84, %76, %101, %102) <{static_mask_dims = array<i64: -9223372036854775808, -9223372036854775808>}> : (tensor<64x64x!tt.ptr<f32>>, tensor<64x64xf32>, index, index) -> ()
    tt.return
  }
}

