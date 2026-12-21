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
    %6 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32>
    %7 = tt.splat %5 : i32 -> tensor<32xi32>
    %8 = arith.addi %7, %6 : tensor<32xi32>
    %9 = tt.splat %arg6 : i32 -> tensor<32xi32>
    %10 = arith.cmpi slt, %8, %9 : tensor<32xi32>
    %11 = arith.muli %4, %c128_i32 : i32
    %12 = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32>
    %13 = tt.splat %11 : i32 -> tensor<128xi32>
    %14 = arith.addi %13, %12 : tensor<128xi32>
    %15 = tt.splat %arg7 : i32 -> tensor<128xi32>
    %16 = arith.cmpi slt, %14, %15 : tensor<128xi32>
    %17 = tt.expand_dims %8 {axis = 1 : i32} : tensor<32xi32> -> tensor<32x1xi32>
    %18 = tt.splat %arg9 : i32 -> tensor<32x1xi32>
    %19 = arith.muli %18, %17 : tensor<32x1xi32>
    %20 = tt.expand_dims %6 {axis = 0 : i32} : tensor<32xi32> -> tensor<1x32xi32>
    %21 = tt.broadcast %19 : tensor<32x1xi32> -> tensor<32x32xi32>
    %22 = tt.broadcast %20 : tensor<1x32xi32> -> tensor<32x32xi32>
    %23 = arith.addi %21, %22 : tensor<32x32xi32>
    %24 = tt.expand_dims %6 {axis = 1 : i32} : tensor<32xi32> -> tensor<32x1xi32>
    %25 = tt.splat %arg10 : i32 -> tensor<32x1xi32>
    %26 = arith.muli %25, %24 : tensor<32x1xi32>
    %27 = tt.expand_dims %14 {axis = 0 : i32} : tensor<128xi32> -> tensor<1x128xi32>
    %28 = tt.broadcast %26 : tensor<32x1xi32> -> tensor<32x128xi32>
    %29 = tt.broadcast %27 : tensor<1x128xi32> -> tensor<32x128xi32>
    %30 = arith.addi %28, %29 : tensor<32x128xi32>
    %31 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<32x32x!tt.ptr<f32>>
    %32 = tt.addptr %31, %23 : tensor<32x32x!tt.ptr<f32>>, tensor<32x32xi32>
    %33 = tt.splat %arg1 : !tt.ptr<f32> -> tensor<32x128x!tt.ptr<f32>>
    %34 = tt.addptr %33, %30 : tensor<32x128x!tt.ptr<f32>>, tensor<32x128xi32>
    %35 = tt.splat %arg2 : !tt.ptr<f32> -> tensor<32x!tt.ptr<f32>>
    %36 = tt.addptr %35, %8 : tensor<32x!tt.ptr<f32>>, tensor<32xi32>
    %37 = tt.splat %arg3 : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>>
    %38 = tt.addptr %37, %14 : tensor<128x!tt.ptr<f32>>, tensor<128xi32>
    %39 = arith.addi %arg8, %c31_i32 : i32
    %40 = arith.divsi %39, %c32_i32 : i32
    %41 = tt.splat %arg8 : i32 -> tensor<32xi32>
    %42 = tt.expand_dims %10 {axis = 1 : i32} : tensor<32xi1> -> tensor<32x1xi1>
    %43 = tt.broadcast %42 : tensor<32x1xi1> -> tensor<32x32xi1>
    %44 = tt.expand_dims %16 {axis = 0 : i32} : tensor<128xi1> -> tensor<1x128xi1>
    %45 = tt.broadcast %44 : tensor<1x128xi1> -> tensor<32x128xi1>
    %46 = arith.muli %arg10, %c32_i32 : i32
    %47 = tt.splat %46 : i32 -> tensor<32x128xi32>
    %48:4 = scf.for %arg12 = %c0_i32 to %40 step %c1_i32 iter_args(%arg13 = %cst, %arg14 = %6, %arg15 = %32, %arg16 = %34) -> (tensor<32x128xf32>, tensor<32xi32>, tensor<32x32x!tt.ptr<f32>>, tensor<32x128x!tt.ptr<f32>>)  : i32 {
      %76 = arith.cmpi slt, %arg14, %41 : tensor<32xi32>
      %77 = tt.expand_dims %76 {axis = 0 : i32} : tensor<32xi1> -> tensor<1x32xi1>
      %78 = tt.broadcast %77 : tensor<1x32xi1> -> tensor<32x32xi1>
      %79 = arith.andi %43, %78 : tensor<32x32xi1>
      %80 = tt.load %arg15, %79 : tensor<32x32x!tt.ptr<f32>>
      %81 = tt.expand_dims %76 {axis = 1 : i32} : tensor<32xi1> -> tensor<32x1xi1>
      %82 = tt.broadcast %81 : tensor<32x1xi1> -> tensor<32x128xi1>
      %83 = arith.andi %82, %45 : tensor<32x128xi1>
      %84 = tt.load %arg16, %83 : tensor<32x128x!tt.ptr<f32>>
      %85 = tt.dot %80, %84, %arg13, inputPrecision = tf32 : tensor<32x32xf32> * tensor<32x128xf32> -> tensor<32x128xf32>
      %86 = arith.addi %arg14, %cst_1 : tensor<32xi32>
      %87 = tt.addptr %arg15, %cst_0 : tensor<32x32x!tt.ptr<f32>>, tensor<32x32xi32>
      %88 = tt.addptr %arg16, %47 : tensor<32x128x!tt.ptr<f32>>, tensor<32x128xi32>
      scf.yield %85, %86, %87, %88 : tensor<32x128xf32>, tensor<32xi32>, tensor<32x32x!tt.ptr<f32>>, tensor<32x128x!tt.ptr<f32>>
    }
    %49 = tt.expand_dims %10 {axis = 1 : i32} : tensor<32xi1> -> tensor<32x1xi1>
    %50 = tt.expand_dims %36 {axis = 1 : i32} : tensor<32x!tt.ptr<f32>> -> tensor<32x1x!tt.ptr<f32>>
    %51 = tt.load %50, %49 : tensor<32x1x!tt.ptr<f32>>
    %52 = tt.broadcast %51 : tensor<32x1xf32> -> tensor<32x128xf32>
    %53 = arith.mulf %52, %48#0 : tensor<32x128xf32>
    %54 = tt.expand_dims %16 {axis = 1 : i32} : tensor<128xi1> -> tensor<128x1xi1>
    %55 = tt.expand_dims %38 {axis = 1 : i32} : tensor<128x!tt.ptr<f32>> -> tensor<128x1x!tt.ptr<f32>>
    %56 = tt.load %55, %54 : tensor<128x1x!tt.ptr<f32>>
    %57 = tt.trans %56 {order = array<i32: 1, 0>} : tensor<128x1xf32> -> tensor<1x128xf32>
    %58 = tt.broadcast %57 : tensor<1x128xf32> -> tensor<32x128xf32>
    %59 = arith.mulf %58, %53 : tensor<32x128xf32>
    %60 = tt.ptr_to_int %arg5 : !tt.ptr<f32> -> i64
    %61 = arith.cmpi ne, %60, %c0_i64 : i64
    %62 = scf.if %61 -> (tensor<32x128xf32>) {
      %76 = tt.splat %arg5 : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>>
      %77 = tt.addptr %76, %14 : tensor<128x!tt.ptr<f32>>, tensor<128xi32>
      %78 = tt.load %77, %16 : tensor<128x!tt.ptr<f32>>
      %79 = tt.expand_dims %78 {axis = 0 : i32} : tensor<128xf32> -> tensor<1x128xf32>
      %80 = tt.broadcast %79 : tensor<1x128xf32> -> tensor<32x128xf32>
      %81 = arith.addf %59, %80 : tensor<32x128xf32>
      scf.yield %81 : tensor<32x128xf32>
    } else {
      scf.yield %59 : tensor<32x128xf32>
    }
    %63 = tt.splat %arg11 : i32 -> tensor<32x1xi32>
    %64 = arith.muli %63, %17 : tensor<32x1xi32>
    %65 = tt.splat %arg4 : !tt.ptr<f32> -> tensor<32x1x!tt.ptr<f32>>
    %66 = tt.addptr %65, %64 : tensor<32x1x!tt.ptr<f32>>, tensor<32x1xi32>
    %67 = tt.broadcast %66 : tensor<32x1x!tt.ptr<f32>> -> tensor<32x128x!tt.ptr<f32>>
    %68 = tt.addptr %67, %29 : tensor<32x128x!tt.ptr<f32>>, tensor<32x128xi32>
    %69 = tt.splat %arg6 : i32 -> tensor<32x1xi32>
    %70 = arith.cmpi slt, %17, %69 : tensor<32x1xi32>
    %71 = tt.splat %arg7 : i32 -> tensor<1x128xi32>
    %72 = arith.cmpi slt, %27, %71 : tensor<1x128xi32>
    %73 = tt.broadcast %70 : tensor<32x1xi1> -> tensor<32x128xi1>
    %74 = tt.broadcast %72 : tensor<1x128xi1> -> tensor<32x128xi1>
    %75 = arith.andi %73, %74 : tensor<32x128xi1>
    tt.store %68, %62, %75 : tensor<32x128x!tt.ptr<f32>>
    tt.return
  }
}

