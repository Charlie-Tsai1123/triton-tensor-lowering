module {
  tt.func public @scaled_mm_kernel(%arg0: !tt.ptr<i8> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 1024, 1024>, tts.parent_shape = array<i64: 1048576>, tts.parent_strides = array<i64: 1>}, %arg1: !tt.ptr<i8> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 1024, 1024>, tts.parent_shape = array<i64: 1048576>, tts.parent_strides = array<i64: 1>}, %arg2: !tt.ptr<f32> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 1024>, tts.parent_shape = array<i64: 1024>, tts.parent_strides = array<i64: 1>}, %arg3: !tt.ptr<f32> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 1024>, tts.parent_shape = array<i64: 1024>, tts.parent_strides = array<i64: 1>}, %arg4: !tt.ptr<f32> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 1024, 1024>, tts.parent_shape = array<i64: 1048576>, tts.parent_strides = array<i64: 1>}, %arg5: !tt.ptr<f32> {tt.divisibility = 16 : i32, tts.logical_shape = array<i64: 1024>, tts.parent_shape = array<i64: 1024>, tts.parent_strides = array<i64: 1>}, %arg6: i32 {tt.divisibility = 16 : i32}, %arg7: i32 {tt.divisibility = 16 : i32}, %arg8: i32 {tt.divisibility = 16 : i32}, %arg9: i32 {tt.divisibility = 16 : i32}, %arg10: i32 {tt.divisibility = 16 : i32}, %arg11: i32 {tt.divisibility = 16 : i32}) attributes {noinline = false, tts.assume_disjoint_args, tts.grid = array<i64: 256, 1, 1>} {
    %c32768 = arith.constant 32768 : index
    %c128 = arith.constant 128 : index
    %c32 = arith.constant 32 : index
    %c1024 = arith.constant 1024 : index
    %c1 = arith.constant 1 : index
    %c8_i32 = arith.constant 8 : i32
    %c32_i32 = arith.constant 32 : i32
    %c128_i32 = arith.constant 128 : i32
    %cst = arith.constant dense<32> : tensor<32xi32>
    %c0_i64 = arith.constant 0 : i64
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %cst_0 = arith.constant dense<0> : tensor<32x128xi32>
    %c0 = arith.constant 0 : index
    %0 = tt.get_program_id x : i32
    %1 = arith.divsi %0, %c8_i32 : i32
    %2 = arith.remsi %0, %c8_i32 : i32
    %3 = arith.muli %1, %c32_i32 : i32
    %4 = arith.index_cast %3 : i32 to index
    %5 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32>
    %6 = arith.muli %2, %c128_i32 : i32
    %7 = arith.index_cast %6 : i32 to index
    %8 = arith.muli %4, %c1024 : index
    %9 = tts.make_tptr %arg2 to sizes: [32], strides: [1], offsets: [%4], shape: [0], order: [] : <f32> to tensor<32x!tt.ptr<f32>>
    %10 = tts.make_tptr %arg3 to sizes: [128], strides: [1], offsets: [%7], shape: [0], order: [] : <f32> to tensor<128x!tt.ptr<f32>>
    %11:5 = scf.for %arg12 = %c0_i32 to %c32_i32 step %c1_i32 iter_args(%arg13 = %cst_0, %arg14 = %5, %arg15 = %c0, %arg16 = %8, %arg17 = %c0) -> (tensor<32x128xi32>, tensor<32xi32>, index, index, index)  : i32 {
      %36 = tts.make_tptr %arg1 to sizes: [32, 128], strides: [%c1024, %c1], offsets: [%arg17, %7], shape: [0, 0], order: [] : <i8> to tensor<32x128x!tt.ptr<i8>>
      %37 = tts.make_tptr %arg0 to sizes: [32, 32], strides: [%c1024, %c1], offsets: [%arg16, %c0], shape: [0, 0], order: [] : <i8> to tensor<32x32x!tt.ptr<i8>>
      %38 = arith.addi %4, %c32 : index
      %39 = arith.minsi %38, %c1024 : index
      %40 = arith.maxsi %39, %4 : index
      %41 = arith.subi %40, %4 : index
      %42 = arith.addi %arg15, %c32 : index
      %43 = arith.minsi %42, %c1024 : index
      %44 = arith.maxsi %43, %arg15 : index
      %45 = arith.subi %44, %arg15 : index
      %46 = arith.minsi %41, %c32 : index
      %47 = arith.minsi %45, %c32 : index
      %48 = "tts.load"(%37, %46, %47) <{operandSegmentSizes = array<i32: 1, 2, 0>, static_mask_dims = array<i64: -9223372036854775808, -9223372036854775808>}> : (tensor<32x32x!tt.ptr<i8>>, index, index) -> tensor<32x32xi8>
      %49 = arith.addi %7, %c128 : index
      %50 = arith.minsi %49, %c1024 : index
      %51 = arith.maxsi %50, %7 : index
      %52 = arith.subi %51, %7 : index
      %53 = arith.minsi %52, %c128 : index
      %54 = "tts.load"(%36, %47, %53) <{operandSegmentSizes = array<i32: 1, 2, 0>, static_mask_dims = array<i64: -9223372036854775808, -9223372036854775808>}> : (tensor<32x128x!tt.ptr<i8>>, index, index) -> tensor<32x128xi8>
      %55 = tt.dot %48, %54, %arg13, inputPrecision = tf32 : tensor<32x32xi8> * tensor<32x128xi8> -> tensor<32x128xi32>
      %56 = arith.addi %arg14, %cst : tensor<32xi32>
      %57 = arith.addi %arg16, %c32 : index
      %58 = arith.addi %arg17, %c32768 : index
      scf.yield %55, %56, %42, %57, %58 : tensor<32x128xi32>, tensor<32xi32>, index, index, index
    }
    %12 = arith.addi %4, %c32 : index
    %13 = arith.minsi %12, %c1024 : index
    %14 = arith.maxsi %13, %4 : index
    %15 = arith.subi %14, %4 : index
    %16 = "tts.load"(%9, %15) <{operandSegmentSizes = array<i32: 1, 1, 0>, static_mask_dims = array<i64: -9223372036854775808>}> : (tensor<32x!tt.ptr<f32>>, index) -> tensor<32xf32>
    %17 = tt.expand_dims %16 {axis = 1 : i32} : tensor<32xf32> -> tensor<32x1xf32>
    %18 = arith.sitofp %11#0 : tensor<32x128xi32> to tensor<32x128xf32>
    %19 = tt.broadcast %17 : tensor<32x1xf32> -> tensor<32x128xf32>
    %20 = arith.mulf %19, %18 : tensor<32x128xf32>
    %21 = arith.addi %7, %c128 : index
    %22 = arith.minsi %21, %c1024 : index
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
      %36 = tts.make_tptr %arg5 to sizes: [128], strides: [1], offsets: [%7], shape: [0], order: [] : <f32> to tensor<128x!tt.ptr<f32>>
      %37 = "tts.load"(%36, %24) <{operandSegmentSizes = array<i32: 1, 1, 0>, static_mask_dims = array<i64: -9223372036854775808>}> : (tensor<128x!tt.ptr<f32>>, index) -> tensor<128xf32>
      %38 = tt.expand_dims %37 {axis = 0 : i32} : tensor<128xf32> -> tensor<1x128xf32>
      %39 = tt.broadcast %38 : tensor<1x128xf32> -> tensor<32x128xf32>
      %40 = arith.addf %29, %39 : tensor<32x128xf32>
      scf.yield %40 : tensor<32x128xf32>
    } else {
      scf.yield %29 : tensor<32x128xf32>
    }
    %33 = tts.make_tptr %arg4 to sizes: [32, 128], strides: [%c1024, 1], offsets: [%8, %7], shape: [0, 0], order: [] : <f32> to tensor<32x128x!tt.ptr<f32>>
    %34 = arith.minsi %15, %c32 : index
    %35 = arith.minsi %24, %c128 : index
    "tts.store"(%33, %32, %34, %35) <{static_mask_dims = array<i64: -9223372036854775808, -9223372036854775808>}> : (tensor<32x128x!tt.ptr<f32>>, tensor<32x128xf32>, index, index) -> ()
    tt.return
  }
}

