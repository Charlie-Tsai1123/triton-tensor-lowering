module {
  tt.func public @scaled_mm_kernel(%arg0: !tt.ptr<i8> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 512, 1024>, tts.parent_shape = array<i64: 524288>, tts.parent_strides = array<i64: 1>}, %arg1: !tt.ptr<i8> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 1024, 2048>, tts.parent_shape = array<i64: 2097152>, tts.parent_strides = array<i64: 1>}, %arg2: !tt.ptr<f32> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 512>, tts.parent_shape = array<i64: 512>, tts.parent_strides = array<i64: 1>}, %arg3: !tt.ptr<f32> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 2048>, tts.parent_shape = array<i64: 2048>, tts.parent_strides = array<i64: 1>}, %arg4: !tt.ptr<f32> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 512, 2048>, tts.parent_shape = array<i64: 1048576>, tts.parent_strides = array<i64: 1>}, %arg5: !tt.ptr<f32> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 2048>, tts.parent_shape = array<i64: 2048>, tts.parent_strides = array<i64: 1>}, %arg6: i32 {tt.divisibility = 16 : i32}, %arg7: i32 {tt.divisibility = 16 : i32}, %arg8: i32 {tt.divisibility = 16 : i32}, %arg9: i32 {tt.divisibility = 16 : i32}, %arg10: i32 {tt.divisibility = 16 : i32}, %arg11: i32 {tt.divisibility = 16 : i32}) attributes {noinline = false, tts.assume_disjoint_args, tts.grid = array<i64: 256, 1, 1>} {
    %c0_i32 = arith.constant 0 : i32
    %c65536 = arith.constant 65536 : index
    %c128 = arith.constant 128 : index
    %c512 = arith.constant 512 : index
    %c32 = arith.constant 32 : index
    %c2048 = arith.constant 2048 : index
    %c1024 = arith.constant 1024 : index
    %c1 = arith.constant 1 : index
    %c16_i32 = arith.constant 16 : i32
    %c32_i32 = arith.constant 32 : i32
    %c128_i32 = arith.constant 128 : i32
    %cst = arith.constant dense<32> : tensor<32xi32>
    %c0_i64 = arith.constant 0 : i64
    %c1_i32 = arith.constant 1 : i32
    %cst_0 = arith.constant dense<0> : tensor<32x128xi32>
    %c0 = arith.constant 0 : index
    %0 = tt.get_program_id x : i32
    %1 = arith.divsi %0, %c16_i32 : i32
    %2 = arith.remsi %0, %c16_i32 : i32
    %3 = arith.muli %1, %c32_i32 : i32
    %4 = arith.index_cast %3 : i32 to index
    %5 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32>
    %6 = arith.muli %2, %c128_i32 : i32
    %7 = arith.index_cast %6 : i32 to index
    %8 = arith.muli %4, %c1024 : index
    %9 = tts.make_tptr %arg2 to sizes: [32], strides: [1], offsets: [%4], shape: [0], order: [] : <f32> to tensor<32x!tt.ptr<f32>>
    %10 = tts.make_tptr %arg3 to sizes: [128], strides: [1], offsets: [%7], shape: [0], order: [] : <f32> to tensor<128x!tt.ptr<f32>>
    %11:5 = scf.for %arg12 = %c0_i32 to %c32_i32 step %c1_i32 iter_args(%arg13 = %cst_0, %arg14 = %5, %arg15 = %c0, %arg16 = %8, %arg17 = %c0) -> (tensor<32x128xi32>, tensor<32xi32>, index, index, index)  : i32 {
      %37 = tts.make_tptr %arg1 to sizes: [32, 128], strides: [%c2048, %c1], offsets: [%arg17, %7], shape: [0, 0], order: [] : <i8> to tensor<32x128x!tt.ptr<i8>>
      %38 = tts.make_tptr %arg0 to sizes: [32, 32], strides: [%c1024, %c1], offsets: [%arg16, %c0], shape: [0, 0], order: [] : <i8> to tensor<32x32x!tt.ptr<i8>>
      %39 = arith.addi %4, %c32 : index
      %40 = arith.minsi %39, %c512 : index
      %41 = arith.maxsi %40, %4 : index
      %42 = arith.subi %41, %4 : index
      %43 = arith.addi %arg15, %c32 : index
      %44 = arith.minsi %43, %c1024 : index
      %45 = arith.maxsi %44, %arg15 : index
      %46 = arith.subi %45, %arg15 : index
      %47 = arith.minsi %42, %c32 : index
      %48 = arith.minsi %46, %c32 : index
      %49 = "tts.load"(%38, %47, %48) <{operandSegmentSizes = array<i32: 1, 2, 0>, static_mask_dims = array<i64: -9223372036854775808, -9223372036854775808>}> : (tensor<32x32x!tt.ptr<i8>>, index, index) -> tensor<32x32xi8>
      %50 = arith.addi %7, %c128 : index
      %51 = arith.minsi %50, %c2048 : index
      %52 = arith.maxsi %51, %7 : index
      %53 = arith.subi %52, %7 : index
      %54 = arith.minsi %53, %c128 : index
      %55 = "tts.load"(%37, %48, %54) <{operandSegmentSizes = array<i32: 1, 2, 0>, static_mask_dims = array<i64: -9223372036854775808, -9223372036854775808>}> : (tensor<32x128x!tt.ptr<i8>>, index, index) -> tensor<32x128xi8>
      %56 = tt.dot %49, %55, %arg13, inputPrecision = tf32 : tensor<32x32xi8> * tensor<32x128xi8> -> tensor<32x128xi32>
      %57 = arith.addi %arg14, %cst : tensor<32xi32>
      %58 = arith.addi %arg16, %c32 : index
      %59 = arith.addi %arg17, %c65536 : index
      scf.yield %56, %57, %43, %58, %59 : tensor<32x128xi32>, tensor<32xi32>, index, index, index
    }
    %12 = arith.addi %4, %c32 : index
    %13 = arith.minsi %12, %c512 : index
    %14 = arith.maxsi %13, %4 : index
    %15 = arith.subi %14, %4 : index
    %16 = "tts.load"(%9, %15) <{operandSegmentSizes = array<i32: 1, 1, 0>, static_mask_dims = array<i64: -9223372036854775808>}> : (tensor<32x!tt.ptr<f32>>, index) -> tensor<32xf32>
    %17 = tt.expand_dims %16 {axis = 1 : i32} : tensor<32xf32> -> tensor<32x1xf32>
    %18 = arith.sitofp %11#0 : tensor<32x128xi32> to tensor<32x128xf32>
    %19 = tt.broadcast %17 : tensor<32x1xf32> -> tensor<32x128xf32>
    %20 = arith.mulf %19, %18 : tensor<32x128xf32>
    %21 = arith.addi %7, %c128 : index
    %22 = arith.minsi %21, %c2048 : index
    %23 = arith.maxsi %22, %7 : index
    %24 = arith.subi %23, %7 : index
    %25 = "tts.load"(%10, %24) <{operandSegmentSizes = array<i32: 1, 1, 0>, static_mask_dims = array<i64: -9223372036854775808>}> : (tensor<128x!tt.ptr<f32>>, index) -> tensor<128xf32>
    %26 = tt.expand_dims %25 {axis = 1 : i32} : tensor<128xf32> -> tensor<128x1xf32>
    %27 = tt.trans %26 {order = array<i32: 1, 0>} : tensor<128x1xf32> -> tensor<1x128xf32>
    %28 = tt.broadcast %27 : tensor<1x128xf32> -> tensor<32x128xf32>
    %29 = arith.mulf %28, %20 : tensor<32x128xf32>
    %30 = tt.ptr_to_int %arg5 : !tt.ptr<f32> -> i64
    %31 = arith.cmpi ne, %30, %c0_i64 : i64
    %32 = scf.if %31 -> (tensor<32x128xf32>) {
      %37 = tts.make_tptr %arg5 to sizes: [128], strides: [1], offsets: [%7], shape: [0], order: [] : <f32> to tensor<128x!tt.ptr<f32>>
      %38 = "tts.load"(%37, %24) <{operandSegmentSizes = array<i32: 1, 1, 0>, static_mask_dims = array<i64: -9223372036854775808>}> : (tensor<128x!tt.ptr<f32>>, index) -> tensor<128xf32>
      %39 = tt.expand_dims %38 {axis = 0 : i32} : tensor<128xf32> -> tensor<1x128xf32>
      %40 = tt.broadcast %39 : tensor<1x128xf32> -> tensor<32x128xf32>
      %41 = arith.addf %29, %40 : tensor<32x128xf32>
      scf.yield %41 : tensor<32x128xf32>
    } else {
      scf.yield %29 : tensor<32x128xf32>
    }
    %33 = arith.muli %4, %c2048 : index
    %34 = tts.make_tptr %arg4 to sizes: [32, 128], strides: [%c2048, 1], offsets: [%33, %7], shape: [0, 0], order: [] : <f32> to tensor<32x128x!tt.ptr<f32>>
    %35 = arith.minsi %15, %c32 : index
    %36 = arith.minsi %24, %c128 : index
    "tts.store"(%34, %32, %35, %36) <{static_mask_dims = array<i64: -9223372036854775808, -9223372036854775808>}> : (tensor<32x128x!tt.ptr<f32>>, tensor<32x128xf32>, index, index) -> ()
    tt.return
  }
}

