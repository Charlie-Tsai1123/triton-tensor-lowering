module {
  tt.func public @scaled_mm_kernel(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg3: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg4: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg5: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg6: i32 {tt.divisibility = 16 : i32}, %arg7: i32 {tt.divisibility = 16 : i32}, %arg8: i32 {tt.divisibility = 16 : i32}, %arg9: i32 {tt.divisibility = 16 : i32}, %arg10: i32 {tt.divisibility = 16 : i32}, %arg11: i32 {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %c31_i32 = arith.constant 31 : i32
    %cst = arith.constant dense<0.000000e+00> : tensor<32x128xf32>
    %c127_i32 = arith.constant 127 : i32
    %c1_i32 = arith.constant 1 : i32
    %c0_i32 = arith.constant 0 : i32
    %c0_i64 = arith.constant 0 : i64
    %cst_0 = arith.constant dense<32> : tensor<32x32xi32>
    %cst_1 = arith.constant dense<32> : tensor<32xi32>
    %c128_i32 = arith.constant 128 : i32
    %c32_i32 = arith.constant 32 : i32
    %0 = tt.get_program_id x : i32
    %1 = arith.addi %arg7, %c127_i32 : i32
    %2 = arith.divsi %1, %c128_i32 : i32
    %3 = arith.divsi %0, %2 : i32
    %4 = arith.remsi %0, %2 : i32
    %5 = arith.muli %3, %c32_i32 : i32
    %6 = arith.index_cast %5 : i32 to index
    %7 = arith.index_cast %5 : i32 to index
    %8 = arith.index_cast %5 : i32 to index
    %9 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32>
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %10 = builtin.unrealized_conversion_cast to !tt.ptr<none>
    %11 = tt.splat %5 : i32 -> tensor<32xi32>
    %12 = arith.addi %11, %9 : tensor<32xi32>
    %13 = tt.splat %arg6 : i32 -> tensor<32xi32>
    %14 = arith.cmpi slt, %12, %13 : tensor<32xi32>
    %15 = arith.muli %4, %c128_i32 : i32
    %16 = arith.index_cast %15 : i32 to index
    %17 = arith.index_cast %15 : i32 to index
    %18 = arith.index_cast %15 : i32 to index
    %19 = arith.index_cast %15 : i32 to index
    %20 = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32>
    %21 = tt.splat %15 : i32 -> tensor<128xi32>
    %22 = arith.addi %21, %20 : tensor<128xi32>
    %23 = tt.splat %arg7 : i32 -> tensor<128xi32>
    %24 = arith.cmpi slt, %22, %23 : tensor<128xi32>
    %25 = tt.expand_dims %12 {axis = 1 : i32} : tensor<32xi32> -> tensor<32x1xi32>
    %26 = tt.splat %arg9 : i32 -> tensor<32x1xi32>
    %27 = arith.muli %26, %25 : tensor<32x1xi32>
    %28 = tt.expand_dims %9 {axis = 0 : i32} : tensor<32xi32> -> tensor<1x32xi32>
    %29 = tt.broadcast %27 : tensor<32x1xi32> -> tensor<32x32xi32>
    %30 = tt.broadcast %28 : tensor<1x32xi32> -> tensor<32x32xi32>
    %31 = arith.addi %29, %30 : tensor<32x32xi32>
    %32 = tt.expand_dims %9 {axis = 1 : i32} : tensor<32xi32> -> tensor<32x1xi32>
    %33 = tt.splat %arg10 : i32 -> tensor<32x1xi32>
    %34 = arith.muli %33, %32 : tensor<32x1xi32>
    %35 = tt.expand_dims %22 {axis = 0 : i32} : tensor<128xi32> -> tensor<1x128xi32>
    %36 = tt.broadcast %34 : tensor<32x1xi32> -> tensor<32x128xi32>
    %37 = tt.broadcast %35 : tensor<1x128xi32> -> tensor<32x128xi32>
    %38 = arith.addi %36, %37 : tensor<32x128xi32>
    %39 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<32x32x!tt.ptr<f32>>
    %40 = arith.index_cast %arg9 : i32 to index
    %41 = arith.muli %8, %40 : index
    %42 = tts.make_tptr %arg0 to sizes: [32, 32], strides: [%40, 1], offsets: [%41, 0], shape: [0, 0], order: [] : <f32> to tensor<32x32x!tt.ptr<f32>>
    %43 = tt.addptr %39, %31 : tensor<32x32x!tt.ptr<f32>>, tensor<32x32xi32>
    %c0_2 = arith.constant 0 : index
    %c1_3 = arith.constant 1 : index
    %44 = tt.splat %arg1 : !tt.ptr<f32> -> tensor<32x128x!tt.ptr<f32>>
    %45 = arith.index_cast %arg10 : i32 to index
    %46 = tts.make_tptr %arg1 to sizes: [32, 128], strides: [%45, 1], offsets: [0, %19], shape: [0, 0], order: [] : <f32> to tensor<32x128x!tt.ptr<f32>>
    %47 = tt.addptr %44, %38 : tensor<32x128x!tt.ptr<f32>>, tensor<32x128xi32>
    %c0_4 = arith.constant 0 : index
    %c1_5 = arith.constant 1 : index
    %48 = tt.splat %arg2 : !tt.ptr<f32> -> tensor<32x!tt.ptr<f32>>
    %49 = tts.make_tptr %arg2 to sizes: [32], strides: [1], offsets: [%7], shape: [0], order: [] : <f32> to tensor<32x!tt.ptr<f32>>
    %50 = tt.addptr %48, %12 : tensor<32x!tt.ptr<f32>>, tensor<32xi32>
    %51 = tt.splat %arg3 : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>>
    %52 = tts.make_tptr %arg3 to sizes: [128], strides: [1], offsets: [%18], shape: [0], order: [] : <f32> to tensor<128x!tt.ptr<f32>>
    %53 = tt.addptr %51, %22 : tensor<128x!tt.ptr<f32>>, tensor<128xi32>
    %54 = arith.addi %arg8, %c31_i32 : i32
    %55 = arith.divsi %54, %c32_i32 : i32
    %56 = tt.splat %arg8 : i32 -> tensor<32xi32>
    %57 = tt.expand_dims %14 {axis = 1 : i32} : tensor<32xi1> -> tensor<32x1xi1>
    %58 = tt.broadcast %57 : tensor<32x1xi1> -> tensor<32x32xi1>
    %59 = tt.expand_dims %24 {axis = 0 : i32} : tensor<128xi1> -> tensor<1x128xi1>
    %60 = tt.broadcast %59 : tensor<1x128xi1> -> tensor<32x128xi1>
    %61 = arith.muli %arg10, %c32_i32 : i32
    %62 = arith.index_cast %61 : i32 to index
    %63 = tt.splat %61 : i32 -> tensor<32x128xi32>
    %64:17 = scf.for %arg12 = %c0_i32 to %55 step %c1_i32 iter_args(%arg13 = %cst, %arg14 = %9, %arg15 = %c0, %arg16 = %c1, %arg17 = %10, %arg18 = %42, %arg19 = %41, %arg20 = %c0_2, %arg21 = %40, %arg22 = %c1_3, %arg23 = %arg0, %arg24 = %46, %arg25 = %c0_4, %arg26 = %19, %arg27 = %45, %arg28 = %c1_5, %arg29 = %arg1) -> (tensor<32x128xf32>, tensor<32xi32>, index, index, !tt.ptr<none>, tensor<32x32x!tt.ptr<f32>>, index, index, index, index, !tt.ptr<f32>, tensor<32x128x!tt.ptr<f32>>, index, index, index, index, !tt.ptr<f32>)  : i32 {
      %112 = tts.make_tptr %arg1 to sizes: [32, 128], strides: [%arg27, %arg28], offsets: [%arg25, %arg26], shape: [0, 0], order: [] : <f32> to tensor<32x128x!tt.ptr<f32>>
      %113 = tts.make_tptr %arg0 to sizes: [32, 32], strides: [%arg21, %arg22], offsets: [%arg19, %arg20], shape: [0, 0], order: [] : <f32> to tensor<32x32x!tt.ptr<f32>>
      %114 = arith.cmpi slt, %arg14, %56 : tensor<32xi32>
      %115 = tt.expand_dims %114 {axis = 0 : i32} : tensor<32xi1> -> tensor<1x32xi1>
      %116 = tt.broadcast %115 : tensor<1x32xi1> -> tensor<32x32xi1>
      %117 = arith.andi %58, %116 : tensor<32x32xi1>
      %118 = arith.index_cast %5 : i32 to index
      %c32_9 = arith.constant 32 : index
      %119 = arith.addi %c32_9, %118 : index
      %120 = arith.index_cast %arg6 : i32 to index
      %121 = arith.minsi %119, %120 : index
      %122 = arith.maxsi %121, %118 : index
      %123 = arith.subi %122, %118 : index
      %c32_10 = arith.constant 32 : index
      %124 = arith.addi %arg15, %c32_10 : index
      %125 = arith.index_cast %arg8 : i32 to index
      %126 = arith.minsi %124, %125 : index
      %127 = arith.maxsi %126, %arg15 : index
      %128 = arith.subi %127, %arg15 : index
      %c32_11 = arith.constant 32 : index
      %129 = arith.minsi %123, %c32_11 : index
      %c32_12 = arith.constant 32 : index
      %130 = arith.minsi %c32_12, %128 : index
      %131 = "tts.load"(%113, %129, %130) <{operandSegmentSizes = array<i32: 1, 2, 0>, static_mask_dims = array<i64: -9223372036854775808, -9223372036854775808>}> : (tensor<32x32x!tt.ptr<f32>>, index, index) -> tensor<32x32xf32>
      %132 = tt.expand_dims %114 {axis = 1 : i32} : tensor<32xi1> -> tensor<32x1xi1>
      %133 = tt.broadcast %132 : tensor<32x1xi1> -> tensor<32x128xi1>
      %134 = arith.andi %133, %60 : tensor<32x128xi1>
      %c32_13 = arith.constant 32 : index
      %135 = arith.addi %arg15, %c32_13 : index
      %136 = arith.index_cast %arg8 : i32 to index
      %137 = arith.minsi %135, %136 : index
      %138 = arith.maxsi %137, %arg15 : index
      %139 = arith.subi %138, %arg15 : index
      %140 = arith.index_cast %15 : i32 to index
      %c128_14 = arith.constant 128 : index
      %141 = arith.addi %c128_14, %140 : index
      %142 = arith.index_cast %arg7 : i32 to index
      %143 = arith.minsi %141, %142 : index
      %144 = arith.maxsi %143, %140 : index
      %145 = arith.subi %144, %140 : index
      %c32_15 = arith.constant 32 : index
      %146 = arith.minsi %139, %c32_15 : index
      %c128_16 = arith.constant 128 : index
      %147 = arith.minsi %c128_16, %145 : index
      %148 = "tts.load"(%112, %146, %147) <{operandSegmentSizes = array<i32: 1, 2, 0>, static_mask_dims = array<i64: -9223372036854775808, -9223372036854775808>}> : (tensor<32x128x!tt.ptr<f32>>, index, index) -> tensor<32x128xf32>
      %149 = tt.dot %131, %148, %arg13, inputPrecision = tf32 : tensor<32x32xf32> * tensor<32x128xf32> -> tensor<32x128xf32>
      %150 = arith.addi %arg14, %cst_1 : tensor<32xi32>
      %c32_17 = arith.constant 32 : index
      %151 = arith.addi %arg15, %c32_17 : index
      %152 = builtin.unrealized_conversion_cast to !tt.ptr<none>
      %c32_18 = arith.constant 32 : index
      %153 = arith.addi %arg19, %c32_18 : index
      %154 = tts.make_tptr %arg0 to sizes: [32, 32], strides: [%arg21, %arg22], offsets: [%153, %arg20], shape: [0, 0], order: [] : <f32> to tensor<32x32x!tt.ptr<f32>>
      %155 = tt.addptr %arg18, %cst_0 : tensor<32x32x!tt.ptr<f32>>, tensor<32x32xi32>
      %156 = arith.addi %arg25, %62 : index
      %157 = tts.make_tptr %arg1 to sizes: [32, 128], strides: [%arg27, %arg28], offsets: [%156, %arg26], shape: [0, 0], order: [] : <f32> to tensor<32x128x!tt.ptr<f32>>
      %158 = tt.addptr %arg24, %63 : tensor<32x128x!tt.ptr<f32>>, tensor<32x128xi32>
      scf.yield %149, %150, %151, %arg16, %152, %154, %153, %arg20, %arg21, %arg22, %arg0, %157, %156, %arg26, %arg27, %arg28, %arg1 : tensor<32x128xf32>, tensor<32xi32>, index, index, !tt.ptr<none>, tensor<32x32x!tt.ptr<f32>>, index, index, index, index, !tt.ptr<f32>, tensor<32x128x!tt.ptr<f32>>, index, index, index, index, !tt.ptr<f32>
    }
    %65 = tts.make_tptr %arg1 to sizes: [32, 128], strides: [%64#14, %64#15], offsets: [%64#12, %64#13], shape: [0, 0], order: [] : <f32> to tensor<32x128x!tt.ptr<f32>>
    %66 = tts.make_tptr %arg0 to sizes: [32, 32], strides: [%64#8, %64#9], offsets: [%64#6, %64#7], shape: [0, 0], order: [] : <f32> to tensor<32x32x!tt.ptr<f32>>
    %67 = tt.expand_dims %14 {axis = 1 : i32} : tensor<32xi1> -> tensor<32x1xi1>
    %68 = tt.expand_dims %50 {axis = 1 : i32} : tensor<32x!tt.ptr<f32>> -> tensor<32x1x!tt.ptr<f32>>
    %69 = tt.load %68, %67 : tensor<32x1x!tt.ptr<f32>>
    %70 = tt.broadcast %69 : tensor<32x1xf32> -> tensor<32x128xf32>
    %71 = arith.mulf %70, %64#0 : tensor<32x128xf32>
    %72 = tt.expand_dims %24 {axis = 1 : i32} : tensor<128xi1> -> tensor<128x1xi1>
    %73 = tt.expand_dims %53 {axis = 1 : i32} : tensor<128x!tt.ptr<f32>> -> tensor<128x1x!tt.ptr<f32>>
    %74 = tt.load %73, %72 : tensor<128x1x!tt.ptr<f32>>
    %75 = tt.trans %74 {order = array<i32: 1, 0>} : tensor<128x1xf32> -> tensor<1x128xf32>
    %76 = tt.broadcast %75 : tensor<1x128xf32> -> tensor<32x128xf32>
    %77 = arith.mulf %76, %71 : tensor<32x128xf32>
    %78 = tt.ptr_to_int %arg5 : !tt.ptr<f32> -> i64
    %79 = arith.cmpi ne, %78, %c0_i64 : i64
    %80 = scf.if %79 -> (tensor<32x128xf32>) {
      %112 = tt.splat %arg5 : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>>
      %113 = tts.make_tptr %arg5 to sizes: [128], strides: [1], offsets: [%17], shape: [0], order: [] : <f32> to tensor<128x!tt.ptr<f32>>
      %114 = tt.addptr %112, %22 : tensor<128x!tt.ptr<f32>>, tensor<128xi32>
      %115 = arith.index_cast %15 : i32 to index
      %c128_9 = arith.constant 128 : index
      %116 = arith.addi %c128_9, %115 : index
      %117 = arith.index_cast %arg7 : i32 to index
      %118 = arith.minsi %116, %117 : index
      %119 = arith.maxsi %118, %115 : index
      %120 = arith.subi %119, %115 : index
      %121 = "tts.load"(%113, %120) <{operandSegmentSizes = array<i32: 1, 1, 0>, static_mask_dims = array<i64: -9223372036854775808>}> : (tensor<128x!tt.ptr<f32>>, index) -> tensor<128xf32>
      %122 = tt.expand_dims %121 {axis = 0 : i32} : tensor<128xf32> -> tensor<1x128xf32>
      %123 = tt.broadcast %122 : tensor<1x128xf32> -> tensor<32x128xf32>
      %124 = arith.addf %77, %123 : tensor<32x128xf32>
      scf.yield %124 : tensor<32x128xf32>
    } else {
      scf.yield %77 : tensor<32x128xf32>
    }
    %81 = tt.splat %arg11 : i32 -> tensor<32x1xi32>
    %82 = arith.muli %81, %25 : tensor<32x1xi32>
    %83 = tt.splat %arg4 : !tt.ptr<f32> -> tensor<32x1x!tt.ptr<f32>>
    %84 = arith.index_cast %arg11 : i32 to index
    %85 = arith.muli %6, %84 : index
    %86 = tts.make_tptr %arg4 to sizes: [32, 1], strides: [%84, 0], offsets: [%85, 0], shape: [0, 0], order: [] : <f32> to tensor<32x1x!tt.ptr<f32>>
    %87 = tt.addptr %83, %82 : tensor<32x1x!tt.ptr<f32>>, tensor<32x1xi32>
    %88 = tt.broadcast %87 : tensor<32x1x!tt.ptr<f32>> -> tensor<32x128x!tt.ptr<f32>>
    %89 = tts.make_tptr %arg4 to sizes: [32, 128], strides: [%84, 1], offsets: [%85, %16], shape: [0, 0], order: [] : <f32> to tensor<32x128x!tt.ptr<f32>>
    %90 = tt.addptr %88, %37 : tensor<32x128x!tt.ptr<f32>>, tensor<32x128xi32>
    %91 = tt.splat %arg6 : i32 -> tensor<32x1xi32>
    %92 = arith.cmpi slt, %25, %91 : tensor<32x1xi32>
    %93 = tt.splat %arg7 : i32 -> tensor<1x128xi32>
    %94 = arith.cmpi slt, %35, %93 : tensor<1x128xi32>
    %95 = tt.broadcast %92 : tensor<32x1xi1> -> tensor<32x128xi1>
    %96 = tt.broadcast %94 : tensor<1x128xi1> -> tensor<32x128xi1>
    %97 = arith.andi %95, %96 : tensor<32x128xi1>
    %collapsed = tensor.collapse_shape %92 [[0, 1]] : tensor<32x1xi1> into tensor<32xi1>
    %98 = arith.index_cast %5 : i32 to index
    %c32 = arith.constant 32 : index
    %99 = arith.addi %c32, %98 : index
    %100 = arith.index_cast %arg6 : i32 to index
    %101 = arith.minsi %99, %100 : index
    %102 = arith.maxsi %101, %98 : index
    %103 = arith.subi %102, %98 : index
    %collapsed_6 = tensor.collapse_shape %94 [[0, 1]] : tensor<1x128xi1> into tensor<128xi1>
    %104 = arith.index_cast %15 : i32 to index
    %c128 = arith.constant 128 : index
    %105 = arith.addi %c128, %104 : index
    %106 = arith.index_cast %arg7 : i32 to index
    %107 = arith.minsi %105, %106 : index
    %108 = arith.maxsi %107, %104 : index
    %109 = arith.subi %108, %104 : index
    %c32_7 = arith.constant 32 : index
    %110 = arith.minsi %103, %c32_7 : index
    %c128_8 = arith.constant 128 : index
    %111 = arith.minsi %c128_8, %109 : index
    "tts.store"(%89, %80, %110, %111) <{static_mask_dims = array<i64: -9223372036854775808, -9223372036854775808>}> : (tensor<32x128x!tt.ptr<f32>>, tensor<32x128xf32>, index, index) -> ()
    tt.return
  }
}

