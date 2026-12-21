module {
  tt.func public @_log_softmax_kernel(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 64, 2048>, tts.parent_shape = array<i64: 131072>, tts.parent_strides = array<i64: 1>}, %arg1: !tt.ptr<f32> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 64, 2048>, tts.parent_shape = array<i64: 131072>, tts.parent_strides = array<i64: 1>}, %arg2: i32 {tt.divisibility = 16 : i32}, %arg3: i32 {tt.divisibility = 16 : i32}, %arg4: i32 {tt.divisibility = 16 : i32}) attributes {noinline = false, tts.assume_disjoint_args, tts.grid = array<i64: 64, 1, 1>} {
    %c2048 = arith.constant 2048 : index
    %c1024 = arith.constant 1024 : index
    %cst = arith.constant dense<2048> : tensor<1024xi32>
    %c2048_i64 = arith.constant 2048 : i64
    %c2048_i32 = arith.constant 2048 : i32
    %c1024_i32 = arith.constant 1024 : i32
    %c0_i32 = arith.constant 0 : i32
    %cst_0 = arith.constant dense<0.000000e+00> : tensor<1024xf32>
    %cst_1 = arith.constant 0.000000e+00 : f32
    %cst_2 = arith.constant 0xFF800000 : f32
    %0 = tt.get_program_id x : i32
    %1 = arith.extsi %0 : i32 to i64
    %2 = arith.muli %1, %c2048_i64 : i64
    %3 = arith.index_cast %2 : i64 to index
    %4 = scf.for %arg5 = %c0_i32 to %c2048_i32 step %c1024_i32 iter_args(%arg6 = %cst_2) -> (f32)  : i32 {
      %10 = arith.index_cast %arg5 : i32 to index
      %11 = arith.addi %3, %10 : index
      %12 = tts.make_tptr %arg0 to sizes: [1024], strides: [1], offsets: [%11], shape: [0], order: [] : <f32> to tensor<1024x!tt.ptr<f32>>
      %13 = arith.addi %10, %c1024 : index
      %14 = arith.minsi %13, %c2048 : index
      %15 = arith.maxsi %14, %10 : index
      %16 = arith.subi %15, %10 : index
      %17 = "tts.load"(%12, %16, %cst_2) <{operandSegmentSizes = array<i32: 1, 1, 1>, static_mask_dims = array<i64: -9223372036854775808>}> : (tensor<1024x!tt.ptr<f32>>, index, f32) -> tensor<1024xf32>
      %18 = tt.splat %arg6 : f32 -> tensor<1024xf32>
      %19 = arith.maxnumf %17, %18 : tensor<1024xf32>
      %20 = tt.reshape %19 allow_reorder : tensor<1024xf32> -> tensor<1024xf32>
      %21 = "tt.reduce"(%20) <{axis = 0 : i32}> ({
      ^bb0(%arg7: f32, %arg8: f32):
        %22 = arith.maxnumf %arg7, %arg8 : f32
        tt.reduce.return %22 : f32
      }) : (tensor<1024xf32>) -> f32
      scf.yield %21 : f32
    }
    %5 = tt.make_range {end = 1024 : i32, start = 0 : i32} : tensor<1024xi32>
    %6 = tt.splat %4 : f32 -> tensor<1024xf32>
    %7 = scf.for %arg5 = %c0_i32 to %c2048_i32 step %c1024_i32 iter_args(%arg6 = %cst_1) -> (f32)  : i32 {
      %10 = tt.splat %arg5 : i32 -> tensor<1024xi32>
      %11 = arith.addi %10, %5 : tensor<1024xi32>
      %12 = arith.cmpi slt, %11, %cst : tensor<1024xi32>
      %13 = arith.index_cast %arg5 : i32 to index
      %14 = arith.addi %3, %13 : index
      %15 = tts.make_tptr %arg0 to sizes: [1024], strides: [1], offsets: [%14], shape: [0], order: [] : <f32> to tensor<1024x!tt.ptr<f32>>
      %16 = arith.addi %13, %c1024 : index
      %17 = arith.minsi %16, %c2048 : index
      %18 = arith.maxsi %17, %13 : index
      %19 = arith.subi %18, %13 : index
      %20 = "tts.load"(%15, %19, %cst_1) <{operandSegmentSizes = array<i32: 1, 1, 1>, static_mask_dims = array<i64: -9223372036854775808>}> : (tensor<1024x!tt.ptr<f32>>, index, f32) -> tensor<1024xf32>
      %21 = arith.subf %20, %6 : tensor<1024xf32>
      %22 = math.exp %21 : tensor<1024xf32>
      %23 = arith.select %12, %22, %cst_0 : tensor<1024xi1>, tensor<1024xf32>
      %24 = tt.reshape %23 allow_reorder : tensor<1024xf32> -> tensor<1024xf32>
      %25 = "tt.reduce"(%24) <{axis = 0 : i32}> ({
      ^bb0(%arg7: f32, %arg8: f32):
        %27 = arith.addf %arg7, %arg8 : f32
        tt.reduce.return %27 : f32
      }) : (tensor<1024xf32>) -> f32
      %26 = arith.addf %arg6, %25 : f32
      scf.yield %26 : f32
    }
    %8 = math.log %7 : f32
    %9 = tt.splat %8 : f32 -> tensor<1024xf32>
    scf.for %arg5 = %c0_i32 to %c2048_i32 step %c1024_i32  : i32 {
      %10 = arith.index_cast %arg5 : i32 to index
      %11 = arith.addi %3, %10 : index
      %12 = tts.make_tptr %arg0 to sizes: [1024], strides: [1], offsets: [%11], shape: [0], order: [] : <f32> to tensor<1024x!tt.ptr<f32>>
      %13 = arith.addi %10, %c1024 : index
      %14 = arith.minsi %13, %c2048 : index
      %15 = arith.maxsi %14, %10 : index
      %16 = arith.subi %15, %10 : index
      %17 = "tts.load"(%12, %16) <{operandSegmentSizes = array<i32: 1, 1, 0>, static_mask_dims = array<i64: -9223372036854775808>}> : (tensor<1024x!tt.ptr<f32>>, index) -> tensor<1024xf32>
      %18 = arith.subf %17, %6 : tensor<1024xf32>
      %19 = arith.subf %18, %9 : tensor<1024xf32>
      %20 = tts.make_tptr %arg1 to sizes: [1024], strides: [1], offsets: [%11], shape: [0], order: [] : <f32> to tensor<1024x!tt.ptr<f32>>
      "tts.store"(%20, %19, %16) <{static_mask_dims = array<i64: -9223372036854775808>}> : (tensor<1024x!tt.ptr<f32>>, tensor<1024xf32>, index) -> ()
    }
    tt.return
  }
}

