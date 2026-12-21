module {
  tt.func public @_swiglustep_and_mul_kernel(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 16, 2048>, tts.parent_shape = array<i64: 32768>, tts.parent_strides = array<i64: 1>}, %arg1: i32 {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<f16> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 16, 4096>, tts.parent_shape = array<i64: 65536>, tts.parent_strides = array<i64: 1>}, %arg3: i32 {tt.divisibility = 16 : i32}) attributes {noinline = false, tts.assume_disjoint_args, tts.grid = array<i64: 16, 2, 1>} {
    %c2048 = arith.constant 2048 : index
    %c1024 = arith.constant 1024 : index
    %c4096_i64 = arith.constant 4096 : i64
    %c2048_i64 = arith.constant 2048 : i64
    %cst = arith.constant dense<1.000000e+00> : tensor<1024xf32>
    %cst_0 = arith.constant dense<-7.000000e+00> : tensor<1024xf32>
    %cst_1 = arith.constant dense<7.000000e+00> : tensor<1024xf32>
    %c1024_i32 = arith.constant 1024 : i32
    %0 = tt.get_program_id x : i32
    %1 = arith.extsi %0 : i32 to i64
    %2 = tt.get_program_id y : i32
    %3 = arith.muli %1, %c2048_i64 : i64
    %4 = arith.index_cast %3 : i64 to index
    %5 = arith.muli %1, %c4096_i64 : i64
    %6 = arith.index_cast %5 : i64 to index
    %7 = arith.muli %2, %c1024_i32 : i32
    %8 = arith.index_cast %7 : i32 to index
    %9 = arith.addi %6, %8 : index
    %10 = tts.make_tptr %arg2 to sizes: [1024], strides: [1], offsets: [%9], shape: [0], order: [] : <f16> to tensor<1024x!tt.ptr<f16>>
    %11 = arith.addi %8, %c1024 : index
    %12 = arith.minsi %11, %c2048 : index
    %13 = arith.maxsi %12, %8 : index
    %14 = arith.subi %13, %8 : index
    %15 = "tts.load"(%10, %14) <{operandSegmentSizes = array<i32: 1, 1, 0>, static_mask_dims = array<i64: -9223372036854775808>}> : (tensor<1024x!tt.ptr<f16>>, index) -> tensor<1024xf16>
    %16 = arith.extf %15 : tensor<1024xf16> to tensor<1024xf32>
    %17 = arith.addi %9, %c2048 : index
    %18 = tts.make_tptr %arg2 to sizes: [1024], strides: [1], offsets: [%17], shape: [0], order: [] : <f16> to tensor<1024x!tt.ptr<f16>>
    %19 = "tts.load"(%18, %14) <{operandSegmentSizes = array<i32: 1, 1, 0>, static_mask_dims = array<i64: -9223372036854775808>}> : (tensor<1024x!tt.ptr<f16>>, index) -> tensor<1024xf16>
    %20 = arith.extf %19 : tensor<1024xf16> to tensor<1024xf32>
    %21 = arith.negf %16 : tensor<1024xf32>
    %22 = math.exp %21 : tensor<1024xf32>
    %23 = arith.addf %22, %cst : tensor<1024xf32>
    %24 = arith.divf %cst, %23 : tensor<1024xf32>
    %25 = arith.mulf %24, %16 : tensor<1024xf32>
    %26 = arith.minnumf %25, %cst_1 : tensor<1024xf32>
    %27 = arith.maxnumf %20, %cst_0 : tensor<1024xf32>
    %28 = arith.minnumf %27, %cst_1 : tensor<1024xf32>
    %29 = arith.mulf %26, %28 : tensor<1024xf32>
    %30 = arith.truncf %29 : tensor<1024xf32> to tensor<1024xf16>
    %31 = arith.addi %4, %8 : index
    %32 = tts.make_tptr %arg0 to sizes: [1024], strides: [1], offsets: [%31], shape: [0], order: [] : <f16> to tensor<1024x!tt.ptr<f16>>
    "tts.store"(%32, %30, %14) <{static_mask_dims = array<i64: -9223372036854775808>}> : (tensor<1024x!tt.ptr<f16>>, tensor<1024xf16>, index) -> ()
    tt.return
  }
}

