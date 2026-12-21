module {
  tt.func public @scaled_mm_kernel(%arg0: !tt.ptr<i8> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 512, 1024>, tts.parent_shape = array<i64: 524288>, tts.parent_strides = array<i64: 1>}, %arg1: !tt.ptr<i8> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 1024, 2048>, tts.parent_shape = array<i64: 2097152>, tts.parent_strides = array<i64: 1>}, %arg2: !tt.ptr<f32> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 512>, tts.parent_shape = array<i64: 512>, tts.parent_strides = array<i64: 1>}, %arg3: !tt.ptr<f32> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 2048>, tts.parent_shape = array<i64: 2048>, tts.parent_strides = array<i64: 1>}, %arg4: !tt.ptr<f32> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 512, 2048>, tts.parent_shape = array<i64: 1048576>, tts.parent_strides = array<i64: 1>}, %arg5: !tt.ptr<f32> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 2048>, tts.parent_shape = array<i64: 2048>, tts.parent_strides = array<i64: 1>}, %arg6: i32 {tt.divisibility = 16 : i32}, %arg7: i32 {tt.divisibility = 16 : i32}, %arg8: i32 {tt.divisibility = 16 : i32}, %arg9: i32 {tt.divisibility = 16 : i32}, %arg10: i32 {tt.divisibility = 16 : i32}, %arg11: i32 {tt.divisibility = 16 : i32}) attributes {noinline = false, tts.assume_disjoint_args, tts.grid = array<i64: 256, 1, 1>} {
    %cst = arith.constant dense<2048> : tensor<1x128xi32>
    %cst_0 = arith.constant dense<512> : tensor<32x1xi32>
    %cst_1 = arith.constant dense<65536> : tensor<32x128xi32>
    %cst_2 = arith.constant dense<1024> : tensor<32xi32>
    %cst_3 = arith.constant dense<2048> : tensor<32x1xi32>
    %cst_4 = arith.constant dense<1024> : tensor<32x1xi32>
    %cst_5 = arith.constant dense<2048> : tensor<128xi32>
    %cst_6 = arith.constant dense<512> : tensor<32xi32>
    %c16_i32 = arith.constant 16 : i32
    %c32_i32 = arith.constant 32 : i32
    %c128_i32 = arith.constant 128 : i32
    %cst_7 = arith.constant dense<32> : tensor<32xi32>
    %cst_8 = arith.constant dense<32> : tensor<32x32xi32>
    %c0_i64 = arith.constant 0 : i64
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %cst_9 = arith.constant dense<0> : tensor<32x128xi32>
    %c0 = arith.constant 0 : index
    %c0_10 = arith.constant 0 : index
    %c0_11 = arith.constant 0 : index
    %c0_12 = arith.constant 0 : index
    %0 = builtin.unrealized_conversion_cast to !tt.ptr<none>
    %1 = tt.get_program_id x : i32
    %2 = arith.divsi %1, %c16_i32 : i32
    %3 = arith.remsi %1, %c16_i32 : i32
    %4 = arith.muli %2, %c32_i32 : i32
    %5 = arith.index_cast %4 : i32 to index
    %6 = arith.index_cast %4 : i32 to index
    %7 = arith.index_cast %4 : i32 to index
    %8 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32>
    %c0_13 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %9 = builtin.unrealized_conversion_cast to !tt.ptr<none>
    %10 = tt.splat %4 : i32 -> tensor<32xi32>
    %11 = arith.addi %10, %8 : tensor<32xi32>
    %12 = arith.cmpi slt, %11, %cst_6 : tensor<32xi32>
    %13 = arith.muli %3, %c128_i32 : i32
    %14 = arith.index_cast %13 : i32 to index
    %15 = arith.index_cast %13 : i32 to index
    %16 = arith.index_cast %13 : i32 to index
    %17 = arith.index_cast %13 : i32 to index
    %18 = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32>
    %19 = tt.splat %13 : i32 -> tensor<128xi32>
    %20 = arith.addi %19, %18 : tensor<128xi32>
    %21 = arith.cmpi slt, %20, %cst_5 : tensor<128xi32>
    %22 = tt.expand_dims %11 {axis = 1 : i32} : tensor<32xi32> -> tensor<32x1xi32>
    %23 = arith.muli %22, %cst_4 : tensor<32x1xi32>
    %24 = tt.expand_dims %8 {axis = 0 : i32} : tensor<32xi32> -> tensor<1x32xi32>
    %25 = tt.broadcast %23 : tensor<32x1xi32> -> tensor<32x32xi32>
    %26 = tt.broadcast %24 : tensor<1x32xi32> -> tensor<32x32xi32>
    %27 = arith.addi %25, %26 : tensor<32x32xi32>
    %28 = tt.expand_dims %8 {axis = 1 : i32} : tensor<32xi32> -> tensor<32x1xi32>
    %29 = arith.muli %28, %cst_3 : tensor<32x1xi32>
    %30 = tt.expand_dims %20 {axis = 0 : i32} : tensor<128xi32> -> tensor<1x128xi32>
    %31 = tt.broadcast %29 : tensor<32x1xi32> -> tensor<32x128xi32>
    %32 = tt.broadcast %30 : tensor<1x128xi32> -> tensor<32x128xi32>
    %33 = arith.addi %31, %32 : tensor<32x128xi32>
    %34 = tt.splat %arg0 : !tt.ptr<i8> -> tensor<32x32x!tt.ptr<i8>>
    %c1024 = arith.constant 1024 : index
    %c1024_14 = arith.constant 1024 : index
    %35 = arith.muli %7, %c1024_14 : index
    %36 = tts.make_tptr %arg0 to sizes: [32, 32], strides: [%c1024, 1], offsets: [%35, 0], shape: [0, 0], order: [] : <i8> to tensor<32x32x!tt.ptr<i8>>
    %37 = tt.addptr %34, %27 : tensor<32x32x!tt.ptr<i8>>, tensor<32x32xi32>
    %c0_15 = arith.constant 0 : index
    %c1_16 = arith.constant 1 : index
    %38 = tt.splat %arg1 : !tt.ptr<i8> -> tensor<32x128x!tt.ptr<i8>>
    %c2048 = arith.constant 2048 : index
    %39 = tts.make_tptr %arg1 to sizes: [32, 128], strides: [%c2048, 1], offsets: [0, %17], shape: [0, 0], order: [] : <i8> to tensor<32x128x!tt.ptr<i8>>
    %40 = tt.addptr %38, %33 : tensor<32x128x!tt.ptr<i8>>, tensor<32x128xi32>
    %c0_17 = arith.constant 0 : index
    %c1_18 = arith.constant 1 : index
    %41 = tt.splat %arg2 : !tt.ptr<f32> -> tensor<32x!tt.ptr<f32>>
    %42 = tts.make_tptr %arg2 to sizes: [32], strides: [1], offsets: [%6], shape: [0], order: [] : <f32> to tensor<32x!tt.ptr<f32>>
    %43 = tt.addptr %41, %11 : tensor<32x!tt.ptr<f32>>, tensor<32xi32>
    %44 = tt.splat %arg3 : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>>
    %45 = tts.make_tptr %arg3 to sizes: [128], strides: [1], offsets: [%16], shape: [0], order: [] : <f32> to tensor<128x!tt.ptr<f32>>
    %46 = tt.addptr %44, %20 : tensor<128x!tt.ptr<f32>>, tensor<128xi32>
    %47 = tt.expand_dims %12 {axis = 1 : i32} : tensor<32xi1> -> tensor<32x1xi1>
    %48 = tt.broadcast %47 : tensor<32x1xi1> -> tensor<32x32xi1>
    %49 = tt.expand_dims %21 {axis = 0 : i32} : tensor<128xi1> -> tensor<1x128xi1>
    %50 = tt.broadcast %49 : tensor<1x128xi1> -> tensor<32x128xi1>
    %51:22 = scf.for %arg12 = %c0_i32 to %c32_i32 step %c1_i32 iter_args(%arg13 = %cst_9, %arg14 = %c0, %arg15 = %c0_10, %arg16 = %c0_11, %arg17 = %c0_12, %arg18 = %0, %arg19 = %8, %arg20 = %c0_13, %arg21 = %c1, %arg22 = %9, %arg23 = %36, %arg24 = %35, %arg25 = %c0_15, %arg26 = %c1024, %arg27 = %c1_16, %arg28 = %arg0, %arg29 = %39, %arg30 = %c0_17, %arg31 = %17, %arg32 = %c2048, %arg33 = %c1_18, %arg34 = %arg1) -> (tensor<32x128xi32>, index, index, index, index, !tt.ptr<none>, tensor<32xi32>, index, index, !tt.ptr<none>, tensor<32x32x!tt.ptr<i8>>, index, index, index, index, !tt.ptr<i8>, tensor<32x128x!tt.ptr<i8>>, index, index, index, index, !tt.ptr<i8>)  : i32 {
      %102 = tts.make_tptr %arg1 to sizes: [32, 128], strides: [%arg32, %arg33], offsets: [%arg30, %arg31], shape: [0, 0], order: [] : <i8> to tensor<32x128x!tt.ptr<i8>>
      %103 = tts.make_tptr %arg0 to sizes: [32, 32], strides: [%arg26, %arg27], offsets: [%arg24, %arg25], shape: [0, 0], order: [] : <i8> to tensor<32x32x!tt.ptr<i8>>
      %104 = arith.cmpi slt, %arg19, %cst_2 : tensor<32xi32>
      %105 = tt.expand_dims %104 {axis = 0 : i32} : tensor<32xi1> -> tensor<1x32xi1>
      %106 = tt.broadcast %105 : tensor<1x32xi1> -> tensor<32x32xi1>
      %107 = arith.andi %48, %106 : tensor<32x32xi1>
      %108 = arith.index_cast %4 : i32 to index
      %c32_33 = arith.constant 32 : index
      %109 = arith.addi %c32_33, %108 : index
      %c512_34 = arith.constant 512 : index
      %c512_35 = arith.constant 512 : index
      %110 = arith.minsi %109, %c512_35 : index
      %111 = arith.maxsi %110, %108 : index
      %112 = arith.subi %111, %108 : index
      %c32_36 = arith.constant 32 : index
      %113 = arith.addi %arg20, %c32_36 : index
      %c1024_37 = arith.constant 1024 : index
      %c1024_38 = arith.constant 1024 : index
      %114 = arith.minsi %113, %c1024_38 : index
      %115 = arith.maxsi %114, %arg20 : index
      %116 = arith.subi %115, %arg20 : index
      %c32_39 = arith.constant 32 : index
      %117 = arith.minsi %112, %c32_39 : index
      %c32_40 = arith.constant 32 : index
      %118 = arith.minsi %c32_40, %116 : index
      %119 = "tts.load"(%103, %117, %118) <{operandSegmentSizes = array<i32: 1, 2, 0>, static_mask_dims = array<i64: -9223372036854775808, -9223372036854775808>}> : (tensor<32x32x!tt.ptr<i8>>, index, index) -> tensor<32x32xi8>
      %120 = tt.expand_dims %104 {axis = 1 : i32} : tensor<32xi1> -> tensor<32x1xi1>
      %121 = tt.broadcast %120 : tensor<32x1xi1> -> tensor<32x128xi1>
      %122 = arith.andi %121, %50 : tensor<32x128xi1>
      %c32_41 = arith.constant 32 : index
      %123 = arith.addi %arg20, %c32_41 : index
      %c1024_42 = arith.constant 1024 : index
      %c1024_43 = arith.constant 1024 : index
      %124 = arith.minsi %123, %c1024_43 : index
      %125 = arith.maxsi %124, %arg20 : index
      %126 = arith.subi %125, %arg20 : index
      %127 = arith.index_cast %13 : i32 to index
      %c128_44 = arith.constant 128 : index
      %128 = arith.addi %c128_44, %127 : index
      %c2048_45 = arith.constant 2048 : index
      %c2048_46 = arith.constant 2048 : index
      %129 = arith.minsi %128, %c2048_46 : index
      %130 = arith.maxsi %129, %127 : index
      %131 = arith.subi %130, %127 : index
      %c32_47 = arith.constant 32 : index
      %132 = arith.minsi %126, %c32_47 : index
      %c128_48 = arith.constant 128 : index
      %133 = arith.minsi %c128_48, %131 : index
      %134 = "tts.load"(%102, %132, %133) <{operandSegmentSizes = array<i32: 1, 2, 0>, static_mask_dims = array<i64: -9223372036854775808, -9223372036854775808>}> : (tensor<32x128x!tt.ptr<i8>>, index, index) -> tensor<32x128xi8>
      %135 = tt.dot %119, %134, %arg13, inputPrecision = tf32 : tensor<32x32xi8> * tensor<32x128xi8> -> tensor<32x128xi32>
      %structured, %offsets:2, %strides:2, %src = "tts.get_structured_state"(%135) <{resultSegmentSizes = array<i32: 1, 2, 2, 1>}> : (tensor<32x128xi32>) -> (tensor<32x128xi32>, index, index, index, index, !tt.ptr<none>)
      %136 = arith.addi %arg19, %cst_7 : tensor<32xi32>
      %c32_49 = arith.constant 32 : index
      %137 = arith.addi %arg20, %c32_49 : index
      %138 = builtin.unrealized_conversion_cast to !tt.ptr<none>
      %c32_50 = arith.constant 32 : index
      %139 = arith.addi %arg24, %c32_50 : index
      %140 = tts.make_tptr %arg0 to sizes: [32, 32], strides: [%arg26, %arg27], offsets: [%139, %arg25], shape: [0, 0], order: [] : <i8> to tensor<32x32x!tt.ptr<i8>>
      %141 = tt.addptr %arg23, %cst_8 : tensor<32x32x!tt.ptr<i8>>, tensor<32x32xi32>
      %c65536 = arith.constant 65536 : index
      %142 = arith.addi %arg30, %c65536 : index
      %143 = tts.make_tptr %arg1 to sizes: [32, 128], strides: [%arg32, %arg33], offsets: [%142, %arg31], shape: [0, 0], order: [] : <i8> to tensor<32x128x!tt.ptr<i8>>
      %144 = tt.addptr %arg29, %cst_1 : tensor<32x128x!tt.ptr<i8>>, tensor<32x128xi32>
      scf.yield %135, %offsets#0, %offsets#1, %strides#0, %strides#1, %src, %136, %137, %arg21, %138, %140, %139, %arg25, %arg26, %arg27, %arg0, %143, %142, %arg31, %arg32, %arg33, %arg1 : tensor<32x128xi32>, index, index, index, index, !tt.ptr<none>, tensor<32xi32>, index, index, !tt.ptr<none>, tensor<32x32x!tt.ptr<i8>>, index, index, index, index, !tt.ptr<i8>, tensor<32x128x!tt.ptr<i8>>, index, index, index, index, !tt.ptr<i8>
    }
    %52 = tts.make_tptr %arg1 to sizes: [32, 128], strides: [%51#19, %51#20], offsets: [%51#17, %51#18], shape: [0, 0], order: [] : <i8> to tensor<32x128x!tt.ptr<i8>>
    %53 = tts.make_tptr %arg0 to sizes: [32, 32], strides: [%51#13, %51#14], offsets: [%51#11, %51#12], shape: [0, 0], order: [] : <i8> to tensor<32x32x!tt.ptr<i8>>
    %54 = arith.index_cast %4 : i32 to index
    %c32 = arith.constant 32 : index
    %55 = arith.addi %c32, %54 : index
    %c512 = arith.constant 512 : index
    %c512_19 = arith.constant 512 : index
    %56 = arith.minsi %55, %c512_19 : index
    %57 = arith.maxsi %56, %54 : index
    %58 = arith.subi %57, %54 : index
    %59 = "tts.load"(%42, %58) <{operandSegmentSizes = array<i32: 1, 1, 0>, static_mask_dims = array<i64: -9223372036854775808>}> : (tensor<32x!tt.ptr<f32>>, index) -> tensor<32xf32>
    %60 = tt.expand_dims %59 {axis = 1 : i32} : tensor<32xf32> -> tensor<32x1xf32>
    %61 = arith.sitofp %51#0 : tensor<32x128xi32> to tensor<32x128xf32>
    %62 = tt.broadcast %60 : tensor<32x1xf32> -> tensor<32x128xf32>
    %63 = arith.mulf %62, %61 : tensor<32x128xf32>
    %64 = arith.index_cast %13 : i32 to index
    %c128 = arith.constant 128 : index
    %65 = arith.addi %c128, %64 : index
    %c2048_20 = arith.constant 2048 : index
    %c2048_21 = arith.constant 2048 : index
    %66 = arith.minsi %65, %c2048_21 : index
    %67 = arith.maxsi %66, %64 : index
    %68 = arith.subi %67, %64 : index
    %69 = "tts.load"(%45, %68) <{operandSegmentSizes = array<i32: 1, 1, 0>, static_mask_dims = array<i64: -9223372036854775808>}> : (tensor<128x!tt.ptr<f32>>, index) -> tensor<128xf32>
    %70 = tt.expand_dims %69 {axis = 1 : i32} : tensor<128xf32> -> tensor<128x1xf32>
    %71 = tt.trans %70 {order = array<i32: 1, 0>} : tensor<128x1xf32> -> tensor<1x128xf32>
    %72 = tt.broadcast %71 : tensor<1x128xf32> -> tensor<32x128xf32>
    %73 = arith.mulf %72, %63 : tensor<32x128xf32>
    %74 = tt.ptr_to_int %arg5 : !tt.ptr<f32> -> i64
    %75 = arith.cmpi ne, %74, %c0_i64 : i64
    %76 = scf.if %75 -> (tensor<32x128xf32>) {
      %102 = tt.splat %arg5 : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>>
      %103 = tts.make_tptr %arg5 to sizes: [128], strides: [1], offsets: [%15], shape: [0], order: [] : <f32> to tensor<128x!tt.ptr<f32>>
      %104 = tt.addptr %102, %20 : tensor<128x!tt.ptr<f32>>, tensor<128xi32>
      %105 = arith.index_cast %13 : i32 to index
      %c128_33 = arith.constant 128 : index
      %106 = arith.addi %c128_33, %105 : index
      %c2048_34 = arith.constant 2048 : index
      %c2048_35 = arith.constant 2048 : index
      %107 = arith.minsi %106, %c2048_35 : index
      %108 = arith.maxsi %107, %105 : index
      %109 = arith.subi %108, %105 : index
      %110 = "tts.load"(%103, %109) <{operandSegmentSizes = array<i32: 1, 1, 0>, static_mask_dims = array<i64: -9223372036854775808>}> : (tensor<128x!tt.ptr<f32>>, index) -> tensor<128xf32>
      %111 = tt.expand_dims %110 {axis = 0 : i32} : tensor<128xf32> -> tensor<1x128xf32>
      %112 = tt.broadcast %111 : tensor<1x128xf32> -> tensor<32x128xf32>
      %113 = arith.addf %73, %112 : tensor<32x128xf32>
      scf.yield %113 : tensor<32x128xf32>
    } else {
      scf.yield %73 : tensor<32x128xf32>
    }
    %77 = arith.muli %22, %cst_3 : tensor<32x1xi32>
    %78 = tt.splat %arg4 : !tt.ptr<f32> -> tensor<32x1x!tt.ptr<f32>>
    %c2048_22 = arith.constant 2048 : index
    %c2048_23 = arith.constant 2048 : index
    %79 = arith.muli %5, %c2048_23 : index
    %80 = tts.make_tptr %arg4 to sizes: [32, 1], strides: [%c2048_22, 0], offsets: [%79, 0], shape: [0, 0], order: [] : <f32> to tensor<32x1x!tt.ptr<f32>>
    %81 = tt.addptr %78, %77 : tensor<32x1x!tt.ptr<f32>>, tensor<32x1xi32>
    %82 = tt.broadcast %81 : tensor<32x1x!tt.ptr<f32>> -> tensor<32x128x!tt.ptr<f32>>
    %83 = tts.make_tptr %arg4 to sizes: [32, 128], strides: [%c2048_22, 1], offsets: [%79, %14], shape: [0, 0], order: [] : <f32> to tensor<32x128x!tt.ptr<f32>>
    %84 = tt.addptr %82, %32 : tensor<32x128x!tt.ptr<f32>>, tensor<32x128xi32>
    %85 = arith.cmpi slt, %22, %cst_0 : tensor<32x1xi32>
    %86 = arith.cmpi slt, %30, %cst : tensor<1x128xi32>
    %87 = tt.broadcast %85 : tensor<32x1xi1> -> tensor<32x128xi1>
    %88 = tt.broadcast %86 : tensor<1x128xi1> -> tensor<32x128xi1>
    %89 = arith.andi %87, %88 : tensor<32x128xi1>
    %collapsed = tensor.collapse_shape %85 [[0, 1]] : tensor<32x1xi1> into tensor<32xi1>
    %90 = arith.index_cast %4 : i32 to index
    %c32_24 = arith.constant 32 : index
    %91 = arith.addi %c32_24, %90 : index
    %c512_25 = arith.constant 512 : index
    %c512_26 = arith.constant 512 : index
    %92 = arith.minsi %91, %c512_26 : index
    %93 = arith.maxsi %92, %90 : index
    %94 = arith.subi %93, %90 : index
    %collapsed_27 = tensor.collapse_shape %86 [[0, 1]] : tensor<1x128xi1> into tensor<128xi1>
    %95 = arith.index_cast %13 : i32 to index
    %c128_28 = arith.constant 128 : index
    %96 = arith.addi %c128_28, %95 : index
    %c2048_29 = arith.constant 2048 : index
    %c2048_30 = arith.constant 2048 : index
    %97 = arith.minsi %96, %c2048_30 : index
    %98 = arith.maxsi %97, %95 : index
    %99 = arith.subi %98, %95 : index
    %c32_31 = arith.constant 32 : index
    %100 = arith.minsi %94, %c32_31 : index
    %c128_32 = arith.constant 128 : index
    %101 = arith.minsi %c128_32, %99 : index
    "tts.store"(%83, %76, %100, %101) <{static_mask_dims = array<i64: -9223372036854775808, -9223372036854775808>}> : (tensor<32x128x!tt.ptr<f32>>, tensor<32x128xf32>, index, index) -> ()
    tt.return
  }
}

