module {
  func.func @run_kernel(%arg0: tensor<16x4096xf16>) -> tensor<16x2048xf16> {
    %cst = stablehlo.constant dense<1.000000e+00> : tensor<16x2048xf32>
    %cst_0 = stablehlo.constant dense<-7.000000e+00> : tensor<16x2048xf32>
    %cst_1 = stablehlo.constant dense<7.000000e+00> : tensor<16x2048xf32>
    %0 = stablehlo.slice %arg0 [0:16, 0:2048] : (tensor<16x4096xf16>) -> tensor<16x2048xf16>
    %1 = stablehlo.convert %0 : (tensor<16x2048xf16>) -> tensor<16x2048xf32>
    %2 = stablehlo.slice %arg0 [0:16, 2048:4096] : (tensor<16x4096xf16>) -> tensor<16x2048xf16>
    %3 = stablehlo.convert %2 : (tensor<16x2048xf16>) -> tensor<16x2048xf32>
    %4 = stablehlo.negate %1 : tensor<16x2048xf32>
    %5 = stablehlo.exponential %4 : tensor<16x2048xf32>
    %6 = stablehlo.add %5, %cst : tensor<16x2048xf32>
    %7 = stablehlo.divide %cst, %6 : tensor<16x2048xf32>
    %8 = stablehlo.multiply %7, %1 : tensor<16x2048xf32>
    %9 = stablehlo.minimum %8, %cst_1 : tensor<16x2048xf32>
    %10 = stablehlo.compare NE, %cst_1, %cst_1, FLOAT : (tensor<16x2048xf32>, tensor<16x2048xf32>) -> tensor<16x2048xi1>
    %11 = stablehlo.select %10, %8, %9 : tensor<16x2048xi1>, tensor<16x2048xf32>
    %12 = stablehlo.compare NE, %8, %8, FLOAT : (tensor<16x2048xf32>, tensor<16x2048xf32>) -> tensor<16x2048xi1>
    %13 = stablehlo.select %12, %cst_1, %11 : tensor<16x2048xi1>, tensor<16x2048xf32>
    %14 = stablehlo.maximum %3, %cst_0 : tensor<16x2048xf32>
    %15 = stablehlo.compare NE, %cst_0, %cst_0, FLOAT : (tensor<16x2048xf32>, tensor<16x2048xf32>) -> tensor<16x2048xi1>
    %16 = stablehlo.select %15, %3, %14 : tensor<16x2048xi1>, tensor<16x2048xf32>
    %17 = stablehlo.compare NE, %3, %3, FLOAT : (tensor<16x2048xf32>, tensor<16x2048xf32>) -> tensor<16x2048xi1>
    %18 = stablehlo.select %17, %cst_0, %16 : tensor<16x2048xi1>, tensor<16x2048xf32>
    %19 = stablehlo.minimum %18, %cst_1 : tensor<16x2048xf32>
    %20 = stablehlo.compare NE, %cst_1, %cst_1, FLOAT : (tensor<16x2048xf32>, tensor<16x2048xf32>) -> tensor<16x2048xi1>
    %21 = stablehlo.select %20, %18, %19 : tensor<16x2048xi1>, tensor<16x2048xf32>
    %22 = stablehlo.compare NE, %18, %18, FLOAT : (tensor<16x2048xf32>, tensor<16x2048xf32>) -> tensor<16x2048xi1>
    %23 = stablehlo.select %22, %cst_1, %21 : tensor<16x2048xi1>, tensor<16x2048xf32>
    %24 = stablehlo.multiply %13, %23 : tensor<16x2048xf32>
    %25 = stablehlo.convert %24 : (tensor<16x2048xf32>) -> tensor<16x2048xf16>
    return %25 : tensor<16x2048xf16>
  }
}

