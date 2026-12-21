module {
  tt.func public @_swiglustep_and_mul_kernel(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 16, 2048>, tts.parent_shape = array<i64: 32768>, tts.parent_strides = array<i64: 1>}, %arg1: i32 {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<f16> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 16, 4096>, tts.parent_shape = array<i64: 65536>, tts.parent_strides = array<i64: 1>}, %arg3: i32 {tt.divisibility = 16 : i32}) attributes {noinline = false, tts.assume_disjoint_args, tts.grid = array<i64: 16, 2, 1>} {
    %c4096_i64 = arith.constant 4096 : i64
    %c2048_i64 = arith.constant 2048 : i64
    %cst = arith.constant dense<1.000000e+00> : tensor<1024xf32>
    %cst_0 = arith.constant dense<-7.000000e+00> : tensor<1024xf32>
    %cst_1 = arith.constant dense<7.000000e+00> : tensor<1024xf32>
    %cst_2 = arith.constant dense<2048> : tensor<1024xi32>
    %c1024_i32 = arith.constant 1024 : i32
    %0 = tt.get_program_id x : i32
    %1 = arith.extsi %0 : i32 to i64
    %2 = tt.get_program_id y : i32
    %3 = arith.muli %1, %c2048_i64 : i64
    %4 = arith.index_cast %3 : i64 to index
    %5 = tt.addptr %arg0, %3 : !tt.ptr<f16>, i64
    %6 = arith.muli %1, %c4096_i64 : i64
    %7 = arith.index_cast %6 : i64 to index
    %8 = tt.addptr %arg2, %6 : !tt.ptr<f16>, i64
    %9 = arith.muli %2, %c1024_i32 : i32
    %10 = arith.index_cast %9 : i32 to index
    %11 = arith.index_cast %9 : i32 to index
    %12 = tt.make_range {end = 1024 : i32, start = 0 : i32} : tensor<1024xi32>
    %13 = tt.splat %9 : i32 -> tensor<1024xi32>
    %14 = arith.addi %13, %12 : tensor<1024xi32>
    %15 = arith.cmpi slt, %14, %cst_2 : tensor<1024xi32>
    %16 = tt.splat %8 : !tt.ptr<f16> -> tensor<1024x!tt.ptr<f16>>
    %17 = arith.addi %7, %11 : index
    %18 = tts.make_tptr %arg2 to sizes: [1024], strides: [1], offsets: [%17], shape: [0], order: [] : <f16> to tensor<1024x!tt.ptr<f16>>
    %19 = tt.addptr %16, %14 : tensor<1024x!tt.ptr<f16>>, tensor<1024xi32>
    %20 = arith.index_cast %9 : i32 to index
    %c1024 = arith.constant 1024 : index
    %21 = arith.addi %c1024, %20 : index
    %c2048 = arith.constant 2048 : index
    %c2048_3 = arith.constant 2048 : index
    %22 = arith.minsi %21, %c2048_3 : index
    %23 = arith.maxsi %22, %20 : index
    %24 = arith.subi %23, %20 : index
    %25 = "tts.load"(%18, %24) <{operandSegmentSizes = array<i32: 1, 1, 0>, static_mask_dims = array<i64: -9223372036854775808>}> : (tensor<1024x!tt.ptr<f16>>, index) -> tensor<1024xf16>
    %26 = arith.extf %25 : tensor<1024xf16> to tensor<1024xf32>
    %c2048_4 = arith.constant 2048 : index
    %27 = arith.addi %17, %c2048_4 : index
    %28 = tts.make_tptr %arg2 to sizes: [1024], strides: [1], offsets: [%27], shape: [0], order: [] : <f16> to tensor<1024x!tt.ptr<f16>>
    %29 = tt.addptr %19, %cst_2 : tensor<1024x!tt.ptr<f16>>, tensor<1024xi32>
    %30 = arith.index_cast %9 : i32 to index
    %c1024_5 = arith.constant 1024 : index
    %31 = arith.addi %c1024_5, %30 : index
    %c2048_6 = arith.constant 2048 : index
    %c2048_7 = arith.constant 2048 : index
    %32 = arith.minsi %31, %c2048_7 : index
    %33 = arith.maxsi %32, %30 : index
    %34 = arith.subi %33, %30 : index
    %35 = "tts.load"(%28, %34) <{operandSegmentSizes = array<i32: 1, 1, 0>, static_mask_dims = array<i64: -9223372036854775808>}> : (tensor<1024x!tt.ptr<f16>>, index) -> tensor<1024xf16>
    %36 = arith.extf %35 : tensor<1024xf16> to tensor<1024xf32>
    %37 = arith.negf %26 : tensor<1024xf32>
    %38 = math.exp %37 : tensor<1024xf32>
    %39 = arith.addf %38, %cst : tensor<1024xf32>
    %40 = arith.divf %cst, %39 : tensor<1024xf32>
    %41 = arith.mulf %40, %26 : tensor<1024xf32>
    %42 = arith.minnumf %41, %cst_1 : tensor<1024xf32>
    %43 = arith.maxnumf %36, %cst_0 : tensor<1024xf32>
    %44 = arith.minnumf %43, %cst_1 : tensor<1024xf32>
    %45 = arith.mulf %42, %44 : tensor<1024xf32>
    %46 = arith.truncf %45 : tensor<1024xf32> to tensor<1024xf16>
    %47 = tt.splat %5 : !tt.ptr<f16> -> tensor<1024x!tt.ptr<f16>>
    %48 = arith.addi %4, %10 : index
    %49 = tts.make_tptr %arg0 to sizes: [1024], strides: [1], offsets: [%48], shape: [0], order: [] : <f16> to tensor<1024x!tt.ptr<f16>>
    %50 = tt.addptr %47, %14 : tensor<1024x!tt.ptr<f16>>, tensor<1024xi32>
    %51 = arith.index_cast %9 : i32 to index
    %c1024_8 = arith.constant 1024 : index
    %52 = arith.addi %c1024_8, %51 : index
    %c2048_9 = arith.constant 2048 : index
    %c2048_10 = arith.constant 2048 : index
    %53 = arith.minsi %52, %c2048_10 : index
    %54 = arith.maxsi %53, %51 : index
    %55 = arith.subi %54, %51 : index
    "tts.store"(%49, %46, %55) <{static_mask_dims = array<i64: -9223372036854775808>}> : (tensor<1024x!tt.ptr<f16>>, tensor<1024xf16>, index) -> ()
    tt.return
  }
}

