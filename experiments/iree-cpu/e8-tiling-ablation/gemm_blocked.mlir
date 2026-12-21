module {
  func.func @gemm(
      %A: tensor<1024x1024xf32>,
      %B: tensor<1024x1024xf32>
  ) -> tensor<1024x1024xf32> {

    %a = tensor.expand_shape %A [[0, 1], [2, 3]]
        output_shape [32, 32, 32, 32]
        : tensor<1024x1024xf32>
        into tensor<32x32x32x32xf32>

    %b = tensor.expand_shape %B [[0, 1], [2, 3]]
        output_shape [32, 32, 8, 128]
        : tensor<1024x1024xf32>
        into tensor<32x32x8x128xf32>

    %zero = arith.constant 0.0 : f32

    %empty = tensor.empty()
        : tensor<32x32x8x128xf32>

    %init = linalg.fill
        ins(%zero : f32)
        outs(%empty : tensor<32x32x8x128xf32>)
        -> tensor<32x32x8x128xf32>

    %blocked = linalg.generic {
        indexing_maps = [
            affine_map<(mo,no,mi,ni,ko,ki)
                -> (mo,mi,ko,ki)>,
            affine_map<(mo,no,mi,ni,ko,ki)
                -> (ko,ki,no,ni)>,
            affine_map<(mo,no,mi,ni,ko,ki)
                -> (mo,mi,no,ni)>
        ],
        iterator_types = [
            "parallel", "parallel",
            "parallel", "parallel",
            "reduction", "reduction"
        ]
    } ins(%a, %b :
        tensor<32x32x32x32xf32>,
        tensor<32x32x8x128xf32>)
      outs(%init : tensor<32x32x8x128xf32>) {

    ^bb0(%av: f32, %bv: f32, %acc: f32):

        %prod = arith.mulf %av, %bv : f32
        %sum = arith.addf %acc, %prod : f32

        linalg.yield %sum : f32

    } -> tensor<32x32x8x128xf32>

    %C = tensor.collapse_shape %blocked
        [[0, 1], [2, 3]]
        : tensor<32x32x8x128xf32>
        into tensor<1024x1024xf32>

    return %C : tensor<1024x1024xf32>
  }
}
