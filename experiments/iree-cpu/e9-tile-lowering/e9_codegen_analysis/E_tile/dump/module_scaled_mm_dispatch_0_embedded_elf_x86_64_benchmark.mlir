module {
  util.global private @__device_0 = #hal.device.target<"local", [#hal.executable.target<"llvm-cpu", "embedded-elf-x86_64", {cpu = "znver4", cpu_features = "+adx,+aes,+avx,+avx2,+avx512bf16,+avx512bitalg,+avx512bw,+avx512cd,+avx512dq,+avx512f,+avx512ifma,+avx512vbmi,+avx512vbmi2,+avx512vl,+avx512vnni,+avx512vpopcntdq,+bmi,+bmi2,+clflushopt,+clwb,+clzero,+crc32,+cx16,+cx8,+f16c,+fma,+fsgsbase,+fxsr,+gfni,+invpcid,+lzcnt,+mmx,+movbe,+mwaitx,+pclmul,+pku,+popcnt,+prfchw,+rdpid,+rdpru,+rdrnd,+rdseed,+sahf,+sha,+shstk,+sse,+sse2,+sse3,+sse4.1,+sse4.2,+sse4a,+ssse3,+vaes,+vpclmulqdq,+wbnoinvd,+x87,+xsave,+xsavec,+xsaveopt,+xsaves,+64bit,+adx,+aes,-amx-avx512,-amx-bf16,-amx-complex,-amx-fp16,-amx-fp8,-amx-int8,-amx-movrs,-amx-tile,+avx,-avx10.1,-avx10.2,-avx10v2aux,+avx2,+avx512bf16,+avx512bitalg,-avx512bmm,+avx512bw,+avx512cd,+avx512dq,+avx512f,-avx512fp16,+avx512ifma,+avx512vbmi,+avx512vbmi2,+avx512vl,+avx512vnni,-avx512vp2intersect,+avx512vpopcntdq,-avxifma,-avxneconvert,-avxvnni,-avxvnniint16,-avxvnniint8,+bmi,+bmi2,-ccmp,-cf,-cldemote,+clflushopt,+clwb,+clzero,+cmov,-cmpccxadd,+crc32,+cx16,+cx8,-egpr,-enqcmd,+f16c,+fma,-fma4,+fsgsbase,+fxsr,+gfni,-hreset,+invpcid,-jmpabs,-kl,-lwp,+lzcnt,+mmx,+movbe,-movdir64b,-movdiri,-movrs,+mwaitx,-ndd,-nf,+pclmul,-pconfig,+pku,+popcnt,-ppx,-prefetchi,+prfchw,-ptwrite,-push2pop2,-raoint,+rdpid,+rdpru,+rdrnd,+rdseed,-rtm,+sahf,-serialize,-sgx,+sha,-sha512,+shstk,-sm3,-sm4,+sse,+sse2,+sse3,+sse4.1,+sse4.2,+sse4a,+ssse3,-tbm,-tsxldtrk,-uintr,-usermsr,+vaes,+vpclmulqdq,-waitpkg,+wbnoinvd,-widekl,-xop,+xsave,+xsavec,+xsaveopt,+xsaves,-zu", data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128", iree.encoding.resolver = #iree_cpu.cpu_encoding_resolver<>, max_stack_allocation_size = 32768 : i64, native_vector_size = 64 : i64, target_triple = "x86_64-unknown-unknown-eabi-elf"}>]> : !hal.device
  hal.executable private @scaled_mm_dispatch_0 {
    hal.executable.variant public @embedded_elf_x86_64 target(<"llvm-cpu", "embedded-elf-x86_64", {cpu = "znver4", cpu_features = "+adx,+aes,+avx,+avx2,+avx512bf16,+avx512bitalg,+avx512bw,+avx512cd,+avx512dq,+avx512f,+avx512ifma,+avx512vbmi,+avx512vbmi2,+avx512vl,+avx512vnni,+avx512vpopcntdq,+bmi,+bmi2,+clflushopt,+clwb,+clzero,+crc32,+cx16,+cx8,+f16c,+fma,+fsgsbase,+fxsr,+gfni,+invpcid,+lzcnt,+mmx,+movbe,+mwaitx,+pclmul,+pku,+popcnt,+prfchw,+rdpid,+rdpru,+rdrnd,+rdseed,+sahf,+sha,+shstk,+sse,+sse2,+sse3,+sse4.1,+sse4.2,+sse4a,+ssse3,+vaes,+vpclmulqdq,+wbnoinvd,+x87,+xsave,+xsavec,+xsaveopt,+xsaves,+64bit,+adx,+aes,-amx-avx512,-amx-bf16,-amx-complex,-amx-fp16,-amx-fp8,-amx-int8,-amx-movrs,-amx-tile,+avx,-avx10.1,-avx10.2,-avx10v2aux,+avx2,+avx512bf16,+avx512bitalg,-avx512bmm,+avx512bw,+avx512cd,+avx512dq,+avx512f,-avx512fp16,+avx512ifma,+avx512vbmi,+avx512vbmi2,+avx512vl,+avx512vnni,-avx512vp2intersect,+avx512vpopcntdq,-avxifma,-avxneconvert,-avxvnni,-avxvnniint16,-avxvnniint8,+bmi,+bmi2,-ccmp,-cf,-cldemote,+clflushopt,+clwb,+clzero,+cmov,-cmpccxadd,+crc32,+cx16,+cx8,-egpr,-enqcmd,+f16c,+fma,-fma4,+fsgsbase,+fxsr,+gfni,-hreset,+invpcid,-jmpabs,-kl,-lwp,+lzcnt,+mmx,+movbe,-movdir64b,-movdiri,-movrs,+mwaitx,-ndd,-nf,+pclmul,-pconfig,+pku,+popcnt,-ppx,-prefetchi,+prfchw,-ptwrite,-push2pop2,-raoint,+rdpid,+rdpru,+rdrnd,+rdseed,-rtm,+sahf,-serialize,-sgx,+sha,-sha512,+shstk,-sm3,-sm4,+sse,+sse2,+sse3,+sse4.1,+sse4.2,+sse4a,+ssse3,-tbm,-tsxldtrk,-uintr,-usermsr,+vaes,+vpclmulqdq,-waitpkg,+wbnoinvd,-widekl,-xop,+xsave,+xsavec,+xsaveopt,+xsaves,-zu", data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128", iree.encoding.resolver = #iree_cpu.cpu_encoding_resolver<>, max_stack_allocation_size = 32768 : i64, native_vector_size = 64 : i64, target_triple = "x86_64-unknown-unknown-eabi-elf"}>) {
      hal.executable.export public @scaled_mm_dispatch_0_matmul_32x128x32_i8xi8xi32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %c256 = arith.constant 256 : index
        %c1 = arith.constant 1 : index
        hal.return %c256, %c1, %c1 : index, index, index
      }
      builtin.module {
        func.func @scaled_mm_dispatch_0_matmul_32x128x32_i8xi8xi32() attributes {translation_info = #iree_codegen.translation_info<pipeline = #iree_cpu.pipeline<DoubleTilingExpert>>} {
          %c0_i32 = arith.constant 0 : i32
          %c0 = arith.constant 0 : index
          %c128_i32 = arith.constant 128 : i32
          %c32_i32 = arith.constant 32 : i32
          %c8_i32 = arith.constant 8 : i32
          %c1024 = arith.constant 1024 : index
          %c32 = arith.constant 32 : index
          %c32768 = arith.constant 32768 : index
          %c1_i32 = arith.constant 1 : i32
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : memref<1024x1024xi8, #hal.descriptor_type<storage_buffer>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : memref<1024x1024xi8, #hal.descriptor_type<storage_buffer>>
          %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : memref<1024xf32, #hal.descriptor_type<storage_buffer>>
          %3 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(3) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : memref<1024xf32, #hal.descriptor_type<storage_buffer>>
          %4 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(4) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : memref<1024xf32, #hal.descriptor_type<storage_buffer>>
          %5 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(5) alignment(64) offset(%c0) flags(Indirect) : memref<1024x1024xf32, #hal.descriptor_type<storage_buffer>>
          %workgroup_id_x = hal.interface.workgroup.id[0] : index
          %6 = tensor.empty() : tensor<32x128xi32>
          %7 = linalg.fill {lowering_config = #iree_cpu.lowering_config<>} ins(%c0_i32 : i32) outs(%6 : tensor<32x128xi32>) -> tensor<32x128xi32>
          %8 = arith.index_cast %workgroup_id_x : index to i32
          %9 = arith.divsi %8, %c8_i32 : i32
          %10 = arith.remsi %8, %c8_i32 : i32
          %11 = arith.muli %9, %c32_i32 : i32
          %12 = arith.index_cast %11 : i32 to index
          %13 = arith.muli %10, %c128_i32 : i32
          %14 = arith.index_cast %13 : i32 to index
          %15 = arith.muli %12, %c1024 : index
          %16:3 = scf.for %arg0 = %c0_i32 to %c32_i32 step %c1_i32 iter_args(%arg1 = %7, %arg2 = %15, %arg3 = %c0) -> (tensor<32x128xi32>, index, index)  : i32 {
            %26 = arith.divsi %arg2, %c1024 : index
            %27 = arith.remsi %arg2, %c1024 : index
            %subview_5 = memref.subview %0[%26, %27] [32, 32] [1, 1] : memref<1024x1024xi8, #hal.descriptor_type<storage_buffer>> to memref<32x32xi8, strided<[1024, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>
            %28 = iree_codegen.load_from_buffer %subview_5 : memref<32x32xi8, strided<[1024, 1], offset: ?>, #hal.descriptor_type<storage_buffer>> -> tensor<32x32xi8>
            %29 = arith.addi %arg3, %14 : index
            %30 = arith.divsi %29, %c1024 : index
            %31 = arith.remsi %29, %c1024 : index
            %subview_6 = memref.subview %1[%30, %31] [32, 128] [1, 1] : memref<1024x1024xi8, #hal.descriptor_type<storage_buffer>> to memref<32x128xi8, strided<[1024, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>
            %32 = iree_codegen.load_from_buffer %subview_6 : memref<32x128xi8, strided<[1024, 1], offset: ?>, #hal.descriptor_type<storage_buffer>> -> tensor<32x128xi8>
            %33 = linalg.matmul {lowering_config = #iree_cpu.lowering_config<distribution = [8, 64, 0], vector_common_parallel = [8, 32, 0], vector_reduction = [0, 0, 16]>} ins(%28, %32 : tensor<32x32xi8>, tensor<32x128xi8>) outs(%arg1 : tensor<32x128xi32>) -> tensor<32x128xi32>
            %34 = arith.addi %arg2, %c32 : index
            %35 = arith.addi %arg3, %c32768 : index
            scf.yield %33, %34, %35 : tensor<32x128xi32>, index, index
          }
          %subview = memref.subview %2[%12] [32] [1] : memref<1024xf32, #hal.descriptor_type<storage_buffer>> to memref<32xf32, strided<[1], offset: ?>, #hal.descriptor_type<storage_buffer>>
          %17 = iree_codegen.load_from_buffer %subview : memref<32xf32, strided<[1], offset: ?>, #hal.descriptor_type<storage_buffer>> -> tensor<32xf32>
          %expanded = tensor.expand_shape %17 [[0, 1]] output_shape [32, 1] : tensor<32xf32> into tensor<32x1xf32>
          %18 = tensor.empty() : tensor<32x128xf32>
          %subview_0 = memref.subview %3[%14] [128] [1] : memref<1024xf32, #hal.descriptor_type<storage_buffer>> to memref<128xf32, strided<[1], offset: ?>, #hal.descriptor_type<storage_buffer>>
          %19 = iree_codegen.load_from_buffer %subview_0 : memref<128xf32, strided<[1], offset: ?>, #hal.descriptor_type<storage_buffer>> -> tensor<128xf32>
          %expanded_1 = tensor.expand_shape %19 [[0, 1]] output_shape [128, 1] : tensor<128xf32> into tensor<128x1xf32>
          %20 = tensor.empty() : tensor<1x128xf32>
          %transposed = linalg.transpose ins(%expanded_1 : tensor<128x1xf32>) outs(%20 : tensor<1x128xf32>) permutation = [1, 0]  {lowering_config = #iree_cpu.lowering_config<vector_inner_parallel = [0, 16]>}
          %subview_2 = memref.subview %4[%14] [128] [1] : memref<1024xf32, #hal.descriptor_type<storage_buffer>> to memref<128xf32, strided<[1], offset: ?>, #hal.descriptor_type<storage_buffer>>
          %21 = iree_codegen.load_from_buffer %subview_2 : memref<128xf32, strided<[1], offset: ?>, #hal.descriptor_type<storage_buffer>> -> tensor<128xf32>
          %expanded_3 = tensor.expand_shape %21 [[0, 1]] output_shape [1, 128] : tensor<128xf32> into tensor<1x128xf32>
          %22 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (0, d1)>, affine_map<(d0, d1) -> (d0, 0)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%transposed, %expanded, %16#0, %expanded_3 : tensor<1x128xf32>, tensor<32x1xf32>, tensor<32x128xi32>, tensor<1x128xf32>) outs(%18 : tensor<32x128xf32>) attrs =  {lowering_config = #iree_cpu.lowering_config<vector_inner_parallel = [1, 16]>} {
          ^bb0(%in: f32, %in_5: f32, %in_6: i32, %in_7: f32, %out: f32):
            %26 = arith.sitofp %in_6 : i32 to f32
            %27 = arith.mulf %in_5, %26 : f32
            %28 = arith.mulf %in, %27 : f32
            %29 = arith.addf %28, %in_7 : f32
            linalg.yield %29 : f32
          } -> tensor<32x128xf32>
          %23 = arith.addi %15, %14 : index
          %24 = arith.divsi %23, %c1024 : index
          %25 = arith.remsi %23, %c1024 : index
          %subview_4 = memref.subview %5[%24, %25] [32, 128] [1, 1] : memref<1024x1024xf32, #hal.descriptor_type<storage_buffer>> to memref<32x128xf32, strided<[1024, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>
          iree_codegen.store_to_buffer %22, %subview_4 : tensor<32x128xf32> into memref<32x128xf32, strided<[1024, 1], offset: ?>, #hal.descriptor_type<storage_buffer>>
          return
        }
        iree_codegen.dispatch_config @scaled_mm_dispatch_0_matmul_32x128x32_i8xi8xi32 {
        ^bb0(%arg0: !hal.device):
          %c256 = arith.constant 256 : index
          %c1 = arith.constant 1 : index
          iree_codegen.yield %c256, %c1, %c1 : index, index, index
        }
      }
    }
  }
  util.global private mutable @scaled_mm_dispatch_0_embedded_elf_x86_64_scaled_mm_dispatch_0_matmul_32x128x32_i8xi8xi32_buffer : !hal.buffer
  util.initializer {
    %device, %queue_affinity = hal.device.resolve on(#hal.device.affinity<@__device_0>) : !hal.device, i64
    %allocator = hal.device.allocator<%device : !hal.device> : !hal.allocator
    %memory_type = hal.memory_type<"DeviceVisible|DeviceLocal"> : i32
    %buffer_usage = hal.buffer_usage<"TransferSource|TransferTarget|Transfer|DispatchStorageRead|DispatchStorageWrite|DispatchStorage"> : i32
    %c6303744 = arith.constant 6303744 : index
    %buffer = hal.allocator.allocate<%allocator : !hal.allocator> affinity(%queue_affinity) type(%memory_type) usage(%buffer_usage) : !hal.buffer{%c6303744}
    util.global.store %buffer, @scaled_mm_dispatch_0_embedded_elf_x86_64_scaled_mm_dispatch_0_matmul_32x128x32_i8xi8xi32_buffer : !hal.buffer
    util.return
  }
  util.func public @scaled_mm_dispatch_0_embedded_elf_x86_64_scaled_mm_dispatch_0_matmul_32x128x32_i8xi8xi32(%arg0: i32) attributes {iree.abi.stub, iree.reflection = {iree.benchmark = "dispatch"}} {
    %0 = arith.index_cast %arg0 : i32 to index
    %device, %queue_affinity = hal.device.resolve on(#hal.device.affinity<@__device_0>) : !hal.device, i64
    %cmd = hal.command_buffer.create device(%device : !hal.device) mode("OneShot|AllowInlineExecution") categories(Dispatch) affinity(%queue_affinity) : !hal.command_buffer
    %scaled_mm_dispatch_0_embedded_elf_x86_64_scaled_mm_dispatch_0_matmul_32x128x32_i8xi8xi32_buffer = util.global.load @scaled_mm_dispatch_0_embedded_elf_x86_64_scaled_mm_dispatch_0_matmul_32x128x32_i8xi8xi32_buffer : !hal.buffer
    %c0 = arith.constant 0 : index
    %c1048576 = arith.constant 1048576 : index
    %c2097152 = arith.constant 2097152 : index
    %c4096 = arith.constant 4096 : index
    %c2101248 = arith.constant 2101248 : index
    %c2105344 = arith.constant 2105344 : index
    %c2109440 = arith.constant 2109440 : index
    %c4194304 = arith.constant 4194304 : index
    %workgroup_x, %workgroup_y, %workgroup_z = hal.executable.calculate_workgroups device(%device : !hal.device) target(@scaled_mm_dispatch_0::@embedded_elf_x86_64::@scaled_mm_dispatch_0_matmul_32x128x32_i8xi8xi32) : index, index, index
    %exe = hal.executable.lookup device(%device : !hal.device) executable(@scaled_mm_dispatch_0) : !hal.executable
    %function_id = hal.executable.lookup.function target(%exe : !hal.executable) function(@scaled_mm_dispatch_0::@embedded_elf_x86_64::@scaled_mm_dispatch_0_matmul_32x128x32_i8xi8xi32) : i64
    %c1 = arith.constant 1 : index
    scf.for %arg1 = %c0 to %0 step %c1 {
      hal.command_buffer.dispatch<%cmd : !hal.command_buffer> target(%exe : !hal.executable)[%function_id] workgroups([%workgroup_x, %workgroup_y, %workgroup_z]) bindings([
        (%scaled_mm_dispatch_0_embedded_elf_x86_64_scaled_mm_dispatch_0_matmul_32x128x32_i8xi8xi32_buffer : !hal.buffer)[%c0, %c1048576], 
        (%scaled_mm_dispatch_0_embedded_elf_x86_64_scaled_mm_dispatch_0_matmul_32x128x32_i8xi8xi32_buffer : !hal.buffer)[%c1048576, %c1048576], 
        (%scaled_mm_dispatch_0_embedded_elf_x86_64_scaled_mm_dispatch_0_matmul_32x128x32_i8xi8xi32_buffer : !hal.buffer)[%c2097152, %c4096], 
        (%scaled_mm_dispatch_0_embedded_elf_x86_64_scaled_mm_dispatch_0_matmul_32x128x32_i8xi8xi32_buffer : !hal.buffer)[%c2101248, %c4096], 
        (%scaled_mm_dispatch_0_embedded_elf_x86_64_scaled_mm_dispatch_0_matmul_32x128x32_i8xi8xi32_buffer : !hal.buffer)[%c2105344, %c4096], 
        (%scaled_mm_dispatch_0_embedded_elf_x86_64_scaled_mm_dispatch_0_matmul_32x128x32_i8xi8xi32_buffer : !hal.buffer)[%c2109440, %c4194304]
      ]) flags("None")
      hal.command_buffer.execution_barrier<%cmd : !hal.command_buffer> source("Dispatch|CommandRetire") target("CommandIssue|Dispatch") flags("None")
    }
    hal.command_buffer.finalize<%cmd : !hal.command_buffer>
    %1 = util.null : !hal.fence
    %fence = hal.fence.create device(%device : !hal.device) flags("None") : !hal.fence
    hal.device.queue.execute<%device : !hal.device> affinity(%queue_affinity) wait(%1) signal(%fence) commands(%cmd) flags("None")
    %c-1_i32 = arith.constant -1 : i32
    %status = hal.fence.await until([%fence]) timeout_millis(%c-1_i32) flags("None") : i32
    util.status.check_ok %status, "failed to wait on timepoint"
    util.return
  }
}
