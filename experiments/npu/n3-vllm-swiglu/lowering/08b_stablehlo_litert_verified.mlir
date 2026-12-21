module {
  func.func @run_kernel(%arg0: tensor<16x4096xf16>) -> tensor<16x2048xf16> {
    %0 = stablehlo.convert %arg0 : (tensor<16x4096xf16>) -> tensor<16x4096xf32>
    %cst = stablehlo.constant dense<1.000000e+00> : tensor<16x2048xf32>
    %cst_0 = stablehlo.constant dense<-7.000000e+00> : tensor<16x2048xf32>
    %cst_1 = stablehlo.constant dense<7.000000e+00> : tensor<16x2048xf32>
    %1 = stablehlo.slice %0 [0:16, 0:2048] : (tensor<16x4096xf32>) -> tensor<16x2048xf32>
    %2 = stablehlo.slice %0 [0:16, 2048:4096] : (tensor<16x4096xf32>) -> tensor<16x2048xf32>
    %3 = stablehlo.negate %1 : tensor<16x2048xf32>
    %4 = stablehlo.exponential %3 : tensor<16x2048xf32>
    %5 = stablehlo.add %4, %cst : tensor<16x2048xf32>
    %6 = stablehlo.divide %cst, %5 : tensor<16x2048xf32>
    %7 = stablehlo.multiply %6, %1 : tensor<16x2048xf32>
    %8 = stablehlo.minimum %7, %cst_1 : tensor<16x2048xf32>
    %9 = stablehlo.compare NE, %cst_1, %cst_1, FLOAT : (tensor<16x2048xf32>, tensor<16x2048xf32>) -> tensor<16x2048xi1>
    %10 = stablehlo.select %9, %7, %8 : tensor<16x2048xi1>, tensor<16x2048xf32>
    %11 = stablehlo.compare NE, %7, %7, FLOAT : (tensor<16x2048xf32>, tensor<16x2048xf32>) -> tensor<16x2048xi1>
    %12 = stablehlo.select %11, %cst_1, %10 : tensor<16x2048xi1>, tensor<16x2048xf32>
    %13 = stablehlo.maximum %2, %cst_0 : tensor<16x2048xf32>
    %14 = stablehlo.compare NE, %cst_0, %cst_0, FLOAT : (tensor<16x2048xf32>, tensor<16x2048xf32>) -> tensor<16x2048xi1>
    %15 = stablehlo.select %14, %2, %13 : tensor<16x2048xi1>, tensor<16x2048xf32>
    %16 = stablehlo.compare NE, %2, %2, FLOAT : (tensor<16x2048xf32>, tensor<16x2048xf32>) -> tensor<16x2048xi1>
    %17 = stablehlo.select %16, %cst_0, %15 : tensor<16x2048xi1>, tensor<16x2048xf32>
    %18 = stablehlo.minimum %17, %cst_1 : tensor<16x2048xf32>
    %19 = stablehlo.compare NE, %cst_1, %cst_1, FLOAT : (tensor<16x2048xf32>, tensor<16x2048xf32>) -> tensor<16x2048xi1>
    %20 = stablehlo.select %19, %17, %18 : tensor<16x2048xi1>, tensor<16x2048xf32>
    %21 = stablehlo.compare NE, %17, %17, FLOAT : (tensor<16x2048xf32>, tensor<16x2048xf32>) -> tensor<16x2048xi1>
    %22 = stablehlo.select %21, %cst_1, %20 : tensor<16x2048xi1>, tensor<16x2048xf32>
    %23 = stablehlo.multiply %12, %22 : tensor<16x2048xf32>
    %24 = stablehlo.convert %23 : (tensor<16x2048xf32>) -> tensor<16x2048xf16>
    return %24 : tensor<16x2048xf16>
  }
}

