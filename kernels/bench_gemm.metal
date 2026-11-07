// GEMM throughput probes on kim's shapes: C[M,N] = A[M,K] * B[K,N], fp16 in, fp32 accumulate.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct GemmP { uint M, N, K, lda, ldb, ldc; };

// direct: matmul2d writes float to device memory
template <int TM, int TN, int SG>
kernel void probe_direct(device half *A [[buffer(0)]], device half *B [[buffer(1)]], device float *C [[buffer(2)]],
                         constant GemmP &p [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]]) {
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tA(A, dextents<int32_t, 2>(p.K, p.M), array<int32_t, 2>{1, int(p.lda)});
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tB(B, dextents<int32_t, 2>(p.N, p.K), array<int32_t, 2>{1, int(p.ldb)});
    tensor<device float, dextents<int32_t, 2>, tensor_inline> tC(C, dextents<int32_t, 2>(p.N, p.M), array<int32_t, 2>{1, int(p.ldc)});
    constexpr auto d = matmul2d_descriptor(TM, TN, static_cast<int>(dynamic_extent));
    matmul2d<d, execution_simdgroups<SG>> op;
    auto mA = tA.slice(0, int(tg.y) * TM);
    auto mB = tB.slice(int(tg.x) * TN, 0);
    auto mC = tC.slice(int(tg.x) * TN, int(tg.y) * TM);
    op.run(mA, mB, mC);
}

// cooperative: result kept in registers, epilogue (bias) applied, stored as half
template <int TM, int TN, int SG>
kernel void probe_coop(device half *A [[buffer(0)]], device half *B [[buffer(1)]], device half *C [[buffer(2)]],
                       device const float *bias [[buffer(3)]], constant GemmP &p [[buffer(4)]],
                       uint2 tg [[threadgroup_position_in_grid]]) {
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tA(A, dextents<int32_t, 2>(p.K, p.M), array<int32_t, 2>{1, int(p.lda)});
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tB(B, dextents<int32_t, 2>(p.N, p.K), array<int32_t, 2>{1, int(p.ldb)});
    constexpr auto d = matmul2d_descriptor(TM, TN, static_cast<int>(dynamic_extent));
    matmul2d<d, execution_simdgroups<SG>> op;
    auto mA = tA.slice(0, int(tg.y) * TM);
    auto mB = tB.slice(int(tg.x) * TN, 0);
    auto cT = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;
    op.run(mA, mB, cT);
    const int r0 = int(tg.y) * TM, c0 = int(tg.x) * TN;
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (!cT.is_valid_element(i)) continue;
        auto idx = cT.get_multidimensional_index(i);   // (col, row) in the local tile
        const int c = c0 + idx[0], r = r0 + idx[1];
        if (r < int(p.M) && c < int(p.N)) C[ulong(r) * p.ldc + c] = half(cT[i] + bias[c]);
    }
}

#define DIRECT(TM, TN, SG) template [[host_name("probe_direct_" #TM "x" #TN "_" #SG)]] kernel void probe_direct<TM, TN, SG>( \
    device half *, device half *, device float *, constant GemmP &, uint2);
#define COOP(TM, TN, SG) template [[host_name("probe_coop_" #TM "x" #TN "_" #SG)]] kernel void probe_coop<TM, TN, SG>( \
    device half *, device half *, device half *, device const float *, constant GemmP &, uint2);
DIRECT(64, 32, 4) DIRECT(64, 64, 4) DIRECT(128, 64, 4) DIRECT(128, 64, 8) DIRECT(128, 128, 8) DIRECT(64, 128, 4)
COOP(64, 32, 4) COOP(64, 64, 4) COOP(128, 64, 4) COOP(128, 64, 8) COOP(128, 128, 8) COOP(64, 128, 4)

// relaxed-precision fp16 and int8 (int32 accumulate) on the best tile
template <int TM, int TN, int SG>
kernel void probe_relaxed(device half *A [[buffer(0)]], device half *B [[buffer(1)]], device float *C [[buffer(2)]],
                          constant GemmP &p [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]]) {
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tA(A, dextents<int32_t, 2>(p.K, p.M), array<int32_t, 2>{1, int(p.lda)});
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tB(B, dextents<int32_t, 2>(p.N, p.K), array<int32_t, 2>{1, int(p.ldb)});
    tensor<device float, dextents<int32_t, 2>, tensor_inline> tC(C, dextents<int32_t, 2>(p.N, p.M), array<int32_t, 2>{1, int(p.ldc)});
    constexpr auto d = matmul2d_descriptor(TM, TN, static_cast<int>(dynamic_extent), false, false, true);
    matmul2d<d, execution_simdgroups<SG>> op;
    auto mA = tA.slice(0, int(tg.y) * TM); auto mB = tB.slice(int(tg.x) * TN, 0); auto mC = tC.slice(int(tg.x) * TN, int(tg.y) * TM);
    op.run(mA, mB, mC);
}
template <int TM, int TN, int SG>
kernel void probe_i8(device char *A [[buffer(0)]], device char *B [[buffer(1)]], device int *C [[buffer(2)]],
                     constant GemmP &p [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]]) {
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA((device int8_t *)A, dextents<int32_t, 2>(p.K, p.M), array<int32_t, 2>{1, int(p.lda)});
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tB((device int8_t *)B, dextents<int32_t, 2>(p.N, p.K), array<int32_t, 2>{1, int(p.ldb)});
    tensor<device int32_t, dextents<int32_t, 2>, tensor_inline> tC((device int32_t *)C, dextents<int32_t, 2>(p.N, p.M), array<int32_t, 2>{1, int(p.ldc)});
    constexpr auto d = matmul2d_descriptor(TM, TN, static_cast<int>(dynamic_extent));
    matmul2d<d, execution_simdgroups<SG>> op;
    auto mA = tA.slice(0, int(tg.y) * TM); auto mB = tB.slice(int(tg.x) * TN, 0); auto mC = tC.slice(int(tg.x) * TN, int(tg.y) * TM);
    op.run(mA, mB, mC);
}
template [[host_name("probe_relaxed_64x128_4")]] kernel void probe_relaxed<64, 128, 4>(device half *, device half *, device float *, constant GemmP &, uint2);
template [[host_name("probe_i8_64x128_4")]] kernel void probe_i8<64, 128, 4>(device char *, device char *, device int *, constant GemmP &, uint2);
template [[host_name("probe_i8_128x128_4")]] kernel void probe_i8<128, 128, 4>(device char *, device char *, device int *, constant GemmP &, uint2);
template [[host_name("probe_i8_128x128_8")]] kernel void probe_i8<128, 128, 8>(device char *, device char *, device int *, constant GemmP &, uint2);

template <typename TA, typename TB, typename TC, int TM, int TN, int SG>
kernel void probe_t(device uchar *A [[buffer(0)]], device uchar *B [[buffer(1)]], device uchar *C [[buffer(2)]],
                    constant GemmP &p [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]]) {
    using TTA = tensor<device TA, dextents<int32_t, 2>, tensor_inline>;
    using TTB = tensor<device TB, dextents<int32_t, 2>, tensor_inline>;
    using TTC = tensor<device TC, dextents<int32_t, 2>, tensor_inline>;
    TTA tA((typename TTA::data_handle_type)A, dextents<int32_t, 2>(p.K, p.M), array<int32_t, 2>{1, int(p.lda)});
    TTB tB((typename TTB::data_handle_type)B, dextents<int32_t, 2>(p.N, p.K), array<int32_t, 2>{1, int(p.ldb)});
    TTC tC((typename TTC::data_handle_type)C, dextents<int32_t, 2>(p.N, p.M), array<int32_t, 2>{1, int(p.ldc)});
    constexpr auto d = matmul2d_descriptor(TM, TN, static_cast<int>(dynamic_extent));
    matmul2d<d, execution_simdgroups<SG>> op;
    auto mA = tA.slice(0, int(tg.y) * TM); auto mB = tB.slice(int(tg.x) * TN, 0); auto mC = tC.slice(int(tg.x) * TN, int(tg.y) * TM);
    op.run(mA, mB, mC);
}
template [[host_name("probe_fp8_64x128_4")]] kernel void probe_t<metal_fp8_e4m3_format, metal_fp8_e4m3_format, half, 64, 128, 4>(device uchar *, device uchar *, device uchar *, constant GemmP &, uint2);
template [[host_name("probe_fp4_64x128_4")]] kernel void probe_t<metal_fp4_e2m1_format, metal_fp4_e2m1_format, half, 64, 128, 4>(device uchar *, device uchar *, device uchar *, constant GemmP &, uint2);
template [[host_name("probe_h_i4_64x128_4")]] kernel void probe_t<half, int4b_format, half, 64, 128, 4>(device uchar *, device uchar *, device uchar *, constant GemmP &, uint2);
template [[host_name("probe_i8h_64x128_4")]] kernel void probe_t<int8_t, int8_t, int32_t, 64, 128, 4>(device uchar *, device uchar *, device uchar *, constant GemmP &, uint2);
template [[host_name("probe_hh_64x128_4")]] kernel void probe_t<half, half, half, 64, 128, 4>(device uchar *, device uchar *, device uchar *, constant GemmP &, uint2);
template [[host_name("probe_ff_64x128_4")]] kernel void probe_t<float, float, float, 64, 128, 4>(device uchar *, device uchar *, device uchar *, constant GemmP &, uint2);
template [[host_name("probe_ff_64x64_4")]] kernel void probe_t<float, float, float, 64, 64, 4>(device uchar *, device uchar *, device uchar *, constant GemmP &, uint2);
