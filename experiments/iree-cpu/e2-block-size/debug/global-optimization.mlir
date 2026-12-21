module attributes {stream.affinity.default = #hal.device.affinity<@__device_0>} {
  util.global private @__device_0 = #hal.device.target<"local", [#hal.executable.target<"llvm-cpu", "embedded-elf-x86_64", {cpu = "znver4", cpu_features = "+adx,+aes,+avx,+avx2,+avx512bf16,+avx512bitalg,+avx512bw,+avx512cd,+avx512dq,+avx512f,+avx512ifma,+avx512vbmi,+avx512vbmi2,+avx512vl,+avx512vnni,+avx512vpopcntdq,+bmi,+bmi2,+clflushopt,+clwb,+clzero,+crc32,+cx16,+cx8,+f16c,+fma,+fsgsbase,+fxsr,+gfni,+invpcid,+lzcnt,+mmx,+movbe,+mwaitx,+pclmul,+pku,+popcnt,+prfchw,+rdpid,+rdpru,+rdrnd,+rdseed,+sahf,+sha,+shstk,+sse,+sse2,+sse3,+sse4.1,+sse4.2,+sse4a,+ssse3,+vaes,+vpclmulqdq,+wbnoinvd,+x87,+xsave,+xsavec,+xsaveopt,+xsaves,+64bit,+adx,+aes,-amx-avx512,-amx-bf16,-amx-complex,-amx-fp16,-amx-fp8,-amx-int8,-amx-movrs,-amx-tile,+avx,-avx10.1,-avx10.2,-avx10v2aux,+avx2,+avx512bf16,+avx512bitalg,-avx512bmm,+avx512bw,+avx512cd,+avx512dq,+avx512f,-avx512fp16,+avx512ifma,+avx512vbmi,+avx512vbmi2,+avx512vl,+avx512vnni,-avx512vp2intersect,+avx512vpopcntdq,-avxifma,-avxneconvert,-avxvnni,-avxvnniint16,-avxvnniint8,+bmi,+bmi2,-ccmp,-cf,-cldemote,+clflushopt,+clwb,+clzero,+cmov,-cmpccxadd,+crc32,+cx16,+cx8,-egpr,-enqcmd,+f16c,+fma,-fma4,+fsgsbase,+fxsr,+gfni,-hreset,+invpcid,-jmpabs,-kl,-lwp,+lzcnt,+mmx,+movbe,-movdir64b,-movdiri,-movrs,+mwaitx,-ndd,-nf,+pclmul,-pconfig,+pku,+popcnt,-ppx,-prefetchi,+prfchw,-ptwrite,-push2pop2,-raoint,+rdpid,+rdpru,+rdrnd,+rdseed,-rtm,+sahf,-serialize,-sgx,+sha,-sha512,+shstk,-sm3,-sm4,+sse,+sse2,+sse3,+sse4.1,+sse4.2,+sse4a,+ssse3,-tbm,-tsxldtrk,-uintr,-usermsr,+vaes,+vpclmulqdq,-waitpkg,+wbnoinvd,-widekl,-xop,+xsave,+xsavec,+xsaveopt,+xsaves,-zu", data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128", iree.encoding.resolver = #iree_cpu.cpu_encoding_resolver<>, max_stack_allocation_size = 32768 : i64, native_vector_size = 64 : i64, target_triple = "x86_64-unknown-unknown-eabi-elf"}>]> : !hal.device
  util.func public @matmul_kernel(%arg0: !hal.buffer_view, %arg1: !hal.buffer_view) -> !hal.buffer_view attributes {iree.abi.stub, iree.reflection = {iree.abi.declaration = "sync func @matmul_kernel(%input0: tensor<1024x1024xf32>, %input1: tensor<1024x1024xf32>) -> (%output0: tensor<1024x1024xf32>)"}} {
    %cst = arith.constant 0.000000e+00 : f32
    %c128 = arith.constant 128 : index
    %c32 = arith.constant 32 : index
    %c1 = arith.constant 1 : index
    %c0 = arith.constant 0 : index
    %0 = hal.tensor.import %arg0 "input0" : !hal.buffer_view -> tensor<1024x1024xf32>
    %1 = iree_tensor_ext.compute_barrier.start %0 : tensor<1024x1024xf32> -> tensor<1024x1024xf32>
    %2 = hal.tensor.import %arg1 "input1" : !hal.buffer_view -> tensor<1024x1024xf32>
    %3 = iree_tensor_ext.compute_barrier.start %2 : tensor<1024x1024xf32> -> tensor<1024x1024xf32>
    %4 = tensor.empty() : tensor<1024x1024xf32>
    %5 = iree_tensor_ext.compute_barrier.end %4 : tensor<1024x1024xf32> -> tensor<1024x1024xf32>
    %6 = scf.forall (%arg2, %arg3) in (32, 8) shared_outs(%arg4 = %5) -> (tensor<1024x1024xf32>) {
      %8 = arith.muli %arg2, %c32 : index
      %9 = arith.muli %arg3, %c128 : index
      %10 = tensor.empty() : tensor<32x128xf32>
      %11 = linalg.fill ins(%cst : f32) outs(%10 : tensor<32x128xf32>) -> tensor<32x128xf32>
      %12 = scf.for %arg5 = %c0 to %c32 step %c1 iter_args(%arg6 = %11) -> (tensor<32x128xf32>) {
        %13 = arith.muli %arg5, %c32 : index
        %extracted_slice = tensor.extract_slice %1[%8, %13] [32, 32] [1, 1] : tensor<1024x1024xf32> to tensor<32x32xf32>
        %extracted_slice_0 = tensor.extract_slice %3[%13, %9] [32, 128] [1, 1] : tensor<1024x1024xf32> to tensor<32x128xf32>
        %14 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%extracted_slice, %extracted_slice_0 : tensor<32x32xf32>, tensor<32x128xf32>) outs(%11 : tensor<32x128xf32>) {
        ^bb0(%in: f32, %in_1: f32, %out: f32):
          %17 = arith.mulf %in, %in_1 : f32
          %18 = arith.addf %out, %17 : f32
          linalg.yield %18 : f32
        } -> tensor<32x128xf32>
        %15 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%arg6, %14 : tensor<32x128xf32>, tensor<32x128xf32>) outs(%arg6 : tensor<32x128xf32>) {
        ^bb0(%in: f32, %in_1: f32, %out: f32):
          %17 = arith.addf %in, %in_1 : f32
          linalg.yield %17 : f32
        } -> tensor<32x128xf32>
        %16 = iree_tensor_ext.compute_barrier.end %15 : tensor<32x128xf32> -> tensor<32x128xf32>
        scf.yield %16 : tensor<32x128xf32>
      }
      scf.forall.in_parallel {
        tensor.parallel_insert_slice %12 into %arg4[%8, %9] [32, 128] [1, 1] : tensor<32x128xf32> into tensor<1024x1024xf32>
      }
    }
    %7 = hal.tensor.export %6 "output0" : tensor<1024x1024xf32> -> !hal.buffer_view
    util.return %7 : !hal.buffer_view
  }
}