from pathlib import Path

template = """
module {
  func.func @scaled_mm(
      %A: tensor<1024x1024x@IN@>,
      %B: tensor<1024x1024x@IN@>,
      %SA: tensor<1024xf32>,
      %SB: tensor<1024xf32>,
      %Bias: tensor<1024xf32>
  ) -> tensor<1024x1024xf32> {

    %zero = arith.constant @ZERO@ : @ACC@

    %empty = tensor.empty()
        : tensor<1024x1024x@ACC@>

    %init = linalg.fill
        ins(%zero : @ACC@)
        outs(%empty : tensor<1024x1024x@ACC@>)
        -> tensor<1024x1024x@ACC@>

    %dot = linalg.matmul
        ins(%A, %B :
            tensor<1024x1024x@IN@>,
            tensor<1024x1024x@IN@>)
        outs(%init : tensor<1024x1024x@ACC@>)
        -> tensor<1024x1024x@ACC@>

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
        tensor<1024x1024x@ACC@>,
        tensor<1024xf32>,
        tensor<1024xf32>,
        tensor<1024xf32>)
    outs(%out : tensor<1024x1024xf32>) {
      ^bb0(%acc: @ACC@, %sa: f32,
           %sb: f32, %bias: f32, %unused: f32):

        @CAST@

        %x = arith.mulf %sa, @VALUE@ : f32
        %y = arith.mulf %sb, %x : f32
        %z = arith.addf %y, %bias : f32

        linalg.yield %z : f32
    } -> tensor<1024x1024xf32>

    return %result : tensor<1024x1024xf32>
  }
}
"""

for dtype, acc, zero in [
    ("f32", "f32", "0.0"),
    ("i8", "i32", "0"),
]:
    text = template.replace("@IN@", dtype)
    text = text.replace("@ACC@", acc)
    text = text.replace("@ZERO@", zero)

    if dtype == "i8":
        text = text.replace(
            "@CAST@",
            "%acc_f = arith.sitofp %acc : i32 to f32"
        )
        text = text.replace("@VALUE@", "%acc_f")
    else:
        text = text.replace("@CAST@", "")
        text = text.replace("@VALUE@", "%acc")

    Path(f"scaled_{dtype}.mlir").write_text(text)
