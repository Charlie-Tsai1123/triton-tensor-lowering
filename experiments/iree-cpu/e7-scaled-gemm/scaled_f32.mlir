
module {
  func.func @scaled_mm(
      %A: tensor<1024x1024xf32>,
      %B: tensor<1024x1024xf32>,
      %SA: tensor<1024xf32>,
      %SB: tensor<1024xf32>,
      %Bias: tensor<1024xf32>
  ) -> tensor<1024x1024xf32> {

    %zero = arith.constant 0.0 : f32

    %empty = tensor.empty()
        : tensor<1024x1024xf32>

    %init = linalg.fill
        ins(%zero : f32)
        outs(%empty : tensor<1024x1024xf32>)
        -> tensor<1024x1024xf32>

    %dot = linalg.matmul
        ins(%A, %B :
            tensor<1024x1024xf32>,
            tensor<1024x1024xf32>)
        outs(%init : tensor<1024x1024xf32>)
        -> tensor<1024x1024xf32>

    %out = tensor.empty() : tensor<1024x1024xf32>

    %result = linalg.generic {
        indexing_maps = [
            affine_map<(m,n) -> (m,n)>,
            affine_map<(m,n) -> (m)>,
            affine_map<(m,n) -> (n)>,
            affine_map<(m,n) -> (n)>,
            affine_map<(m,n) -> (m,n)>
        ],
        iterator_types = ["parallel", "parallel"]
    }
    ins(%dot, %SA, %SB, %Bias :
        tensor<1024x1024xf32>,
        tensor<1024xf32>,
        tensor<1024xf32>,
        tensor<1024xf32>)
    outs(%out : tensor<1024x1024xf32>) {
      ^bb0(%acc: f32, %sa: f32,
           %sb: f32, %bias: f32, %unused: f32):

        

        %x = arith.mulf %sa, %acc : f32
        %y = arith.mulf %sb, %x : f32
        %z = arith.addf %y, %bias : f32

        linalg.yield %z : f32
    } -> tensor<1024x1024xf32>

    return %result : tensor<1024x1024xf32>
  }
}
