module {
  tt.func public @_log_softmax_kernel(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 64, 2048>, tts.parent_shape = array<i64: 131072>, tts.parent_strides = array<i64: 1>}, %arg1: !tt.ptr<f32> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 64, 2048>, tts.parent_shape = array<i64: 131072>, tts.parent_strides = array<i64: 1>}, %arg2: i32 {tt.divisibility = 16 : i32}, %arg3: i32 {tt.divisibility = 16 : i32}, %arg4: i32 {tt.divisibility = 16 : i32}) attributes {noinline = false, tts.assume_disjoint_args, tts.grid = array<i64: 64, 1, 1>} {
    %cst = arith.constant dense<2048> : tensor<1024xi32>
    %c2048_i64 = arith.constant 2048 : i64
    %c2048_i32 = arith.constant 2048 : i32
    %c1024_i32 = arith.constant 1024 : i32
    %c0_i32 = arith.constant 0 : i32
    %cst_0 = arith.constant dense<0.000000e+00> : tensor<1024xf32>
    %cst_1 = arith.constant 0.000000e+00 : f32
    %cst_2 = arith.constant dense<0xFF800000> : tensor<1024xf32>
    %cst_3 = arith.constant 0xFF800000 : f32
    %0 = tt.get_program_id x : i32
    %1 = arith.extsi %0 : i32 to i64
    %2 = arith.muli %1, %c2048_i64 : i64
    %3 = arith.index_cast %2 : i64 to index
    %4 = tt.addptr %arg0, %2 : !tt.ptr<f32>, i64
    %5 = arith.muli %1, %c2048_i64 : i64
    %6 = arith.index_cast %5 : i64 to index
    %7 = tt.addptr %arg1, %5 : !tt.ptr<f32>, i64
    %8 = tt.make_range {end = 1024 : i32, start = 0 : i32} : tensor<1024xi32>
    %9 = tt.splat %4 : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>>
    %10 = scf.for %arg5 = %c0_i32 to %c2048_i32 step %c1024_i32 iter_args(%arg6 = %cst_3) -> (f32)  : i32 {
      %21 = tt.splat %arg5 : i32 -> tensor<1024xi32>
      %22 = arith.addi %21, %8 : tensor<1024xi32>
      %23 = arith.cmpi slt, %22, %cst : tensor<1024xi32>
      %24 = arith.index_cast %arg5 : i32 to index
      %25 = arith.addi %3, %24 : index
      %26 = tts.make_tptr %arg0 to sizes: [1024], strides: [1], offsets: [%25], shape: [0], order: [] : <f32> to tensor<1024x!tt.ptr<f32>>
      %27 = tt.addptr %9, %22 : tensor<1024x!tt.ptr<f32>>, tensor<1024xi32>
      %28 = arith.index_cast %arg5 : i32 to index
      %c1024 = arith.constant 1024 : index
      %29 = arith.addi %c1024, %28 : index
      %c2048 = arith.constant 2048 : index
      %c2048_4 = arith.constant 2048 : index
      %30 = arith.minsi %29, %c2048_4 : index
      %31 = arith.maxsi %30, %28 : index
      %32 = arith.subi %31, %28 : index
      %cst_5 = arith.constant 0xFF800000 : f32
      %33 = "tts.load"(%26, %32, %cst_5) <{operandSegmentSizes = array<i32: 1, 1, 1>, static_mask_dims = array<i64: -9223372036854775808>}> : (tensor<1024x!tt.ptr<f32>>, index, f32) -> tensor<1024xf32>
      %34 = tt.splat %arg6 : f32 -> tensor<1024xf32>
      %35 = arith.maxnumf %33, %34 : tensor<1024xf32>
      %36 = tt.reshape %35 allow_reorder : tensor<1024xf32> -> tensor<1024xf32>
      %37 = "tt.reduce"(%36) <{axis = 0 : i32}> ({
      ^bb0(%arg7: f32, %arg8: f32):
        %38 = arith.maxnumf %arg7, %arg8 : f32
        tt.reduce.return %38 : f32
      }) : (tensor<1024xf32>) -> f32
      scf.yield %37 : f32
    }
    %11 = tt.make_range {end = 1024 : i32, start = 0 : i32} : tensor<1024xi32>
    %12 = tt.splat %4 : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>>
    %13 = tt.splat %10 : f32 -> tensor<1024xf32>
    %14 = scf.for %arg5 = %c0_i32 to %c2048_i32 step %c1024_i32 iter_args(%arg6 = %cst_1) -> (f32)  : i32 {
      %21 = tt.splat %arg5 : i32 -> tensor<1024xi32>
      %22 = arith.addi %21, %11 : tensor<1024xi32>
      %23 = arith.cmpi slt, %22, %cst : tensor<1024xi32>
      %24 = arith.index_cast %arg5 : i32 to index
      %25 = arith.addi %3, %24 : index
      %26 = tts.make_tptr %arg0 to sizes: [1024], strides: [1], offsets: [%25], shape: [0], order: [] : <f32> to tensor<1024x!tt.ptr<f32>>
      %27 = tt.addptr %12, %22 : tensor<1024x!tt.ptr<f32>>, tensor<1024xi32>
      %28 = arith.index_cast %arg5 : i32 to index
      %c1024 = arith.constant 1024 : index
      %29 = arith.addi %c1024, %28 : index
      %c2048 = arith.constant 2048 : index
      %c2048_4 = arith.constant 2048 : index
      %30 = arith.minsi %29, %c2048_4 : index
      %31 = arith.maxsi %30, %28 : index
      %32 = arith.subi %31, %28 : index
      %cst_5 = arith.constant 0.000000e+00 : f32
      %33 = "tts.load"(%26, %32, %cst_5) <{operandSegmentSizes = array<i32: 1, 1, 1>, static_mask_dims = array<i64: -9223372036854775808>}> : (tensor<1024x!tt.ptr<f32>>, index, f32) -> tensor<1024xf32>
      %34 = arith.subf %33, %13 : tensor<1024xf32>
      %35 = math.exp %34 : tensor<1024xf32>
      %36 = arith.select %23, %35, %cst_0 : tensor<1024xi1>, tensor<1024xf32>
      %37 = tt.reshape %36 allow_reorder : tensor<1024xf32> -> tensor<1024xf32>
      %38 = "tt.reduce"(%37) <{axis = 0 : i32}> ({
      ^bb0(%arg7: f32, %arg8: f32):
        %40 = arith.addf %arg7, %arg8 : f32
        tt.reduce.return %40 : f32
      }) : (tensor<1024xf32>) -> f32
      %39 = arith.addf %arg6, %38 : f32
      scf.yield %39 : f32
    }
    %15 = math.log %14 : f32
    %16 = tt.make_range {end = 1024 : i32, start = 0 : i32} : tensor<1024xi32>
    %17 = tt.splat %4 : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>>
    %18 = tt.splat %10 : f32 -> tensor<1024xf32>
    %19 = tt.splat %15 : f32 -> tensor<1024xf32>
    %20 = tt.splat %7 : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>>
    scf.for %arg5 = %c0_i32 to %c2048_i32 step %c1024_i32  : i32 {
      %21 = tt.splat %arg5 : i32 -> tensor<1024xi32>
      %22 = arith.addi %21, %16 : tensor<1024xi32>
      %23 = arith.cmpi slt, %22, %cst : tensor<1024xi32>
      %24 = arith.index_cast %arg5 : i32 to index
      %25 = arith.addi %3, %24 : index
      %26 = tts.make_tptr %arg0 to sizes: [1024], strides: [1], offsets: [%25], shape: [0], order: [] : <f32> to tensor<1024x!tt.ptr<f32>>
      %27 = tt.addptr %17, %22 : tensor<1024x!tt.ptr<f32>>, tensor<1024xi32>
      %28 = arith.index_cast %arg5 : i32 to index
      %c1024 = arith.constant 1024 : index
      %29 = arith.addi %c1024, %28 : index
      %c2048 = arith.constant 2048 : index
      %c2048_4 = arith.constant 2048 : index
      %30 = arith.minsi %29, %c2048_4 : index
      %31 = arith.maxsi %30, %28 : index
      %32 = arith.subi %31, %28 : index
      %33 = "tts.load"(%26, %32) <{operandSegmentSizes = array<i32: 1, 1, 0>, static_mask_dims = array<i64: -9223372036854775808>}> : (tensor<1024x!tt.ptr<f32>>, index) -> tensor<1024xf32>
      %34 = arith.subf %33, %18 : tensor<1024xf32>
      %35 = arith.subf %34, %19 : tensor<1024xf32>
      %36 = arith.index_cast %arg5 : i32 to index
      %37 = arith.addi %6, %36 : index
      %38 = tts.make_tptr %arg1 to sizes: [1024], strides: [1], offsets: [%37], shape: [0], order: [] : <f32> to tensor<1024x!tt.ptr<f32>>
      %39 = tt.addptr %20, %22 : tensor<1024x!tt.ptr<f32>>, tensor<1024xi32>
      %40 = arith.index_cast %arg5 : i32 to index
      %c1024_5 = arith.constant 1024 : index
      %41 = arith.addi %c1024_5, %40 : index
      %c2048_6 = arith.constant 2048 : index
      %c2048_7 = arith.constant 2048 : index
      %42 = arith.minsi %41, %c2048_7 : index
      %43 = arith.maxsi %42, %40 : index
      %44 = arith.subi %43, %40 : index
      "tts.store"(%38, %35, %44) <{static_mask_dims = array<i64: -9223372036854775808>}> : (tensor<1024x!tt.ptr<f32>>, tensor<1024xf32>, index) -> ()
    }
    tt.return
  }
}

