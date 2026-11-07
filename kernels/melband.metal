// Kim Mel-Band RoFormer on Metal 4.1: STFT, band split, transformer blocks, mask estimator, iSTFT.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include "params.h"
using namespace metal;
using namespace mpp::tensor_ops;

// ---------------------------------------------------------------- FFT 2048, radix-2 DIT in threadgroup memory
static inline void fft2048(threadgroup float2 *buf, device const float2 *tw, uint tid, bool inverse) {
    for (uint half_ = 1; half_ < 2048; half_ <<= 1) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint pos = tid & (half_ - 1);
        const uint i = ((tid - pos) << 1) + pos, j = i + half_;
        float2 w = tw[pos * (1024 / half_)];
        if (inverse) w.y = -w.y;
        const float2 u = buf[i], v = buf[j];
        const float2 vw = float2(v.x * w.x - v.y * w.y, v.x * w.y + v.y * w.x);
        buf[i] = u + vw;
        buf[j] = u - vw;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// audio [2][len] -> spec [2][1025][frames]; torch.stft(center=True, reflect pad, periodic hann)
kernel void stft_fwd(device const float *audio [[buffer(0)]], device const float *win [[buffer(1)]],
                     device const float2 *tw [[buffer(2)]], device float2 *spec [[buffer(3)]],
                     constant StftP &p [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                     uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float2 buf[2048];
    const uint t = tg.x, s = tg.y;
    device const float *x = audio + ulong(s) * p.len;
    for (uint k = tid; k < 2048; k += 1024) {
        int n = int(t) * MB_HOP - 1024 + int(k);
        if (n < 0) n = -n;
        if (n >= int(p.len)) n = 2 * (int(p.len) - 1) - n;
        buf[reverse_bits(k) >> 21] = float2(x[n] * win[k], 0.0f);
    }
    fft2048(buf, tw, tid, false);
    for (uint f = tid; f < MB_FREQS; f += 1024) spec[(ulong(s) * MB_FREQS + f) * p.frames + t] = buf[f];
}

// spec [2][1025][frames] -> windowed frames [2][frames][2048] (c2r: imaginary DC and Nyquist ignored)
kernel void istft_frames(device const float2 *spec [[buffer(0)]], device const float *win [[buffer(1)]],
                         device const float2 *tw [[buffer(2)]], device float *frames [[buffer(3)]],
                         constant IstftP &p [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float2 buf[2048];
    const uint t = tg.x, s = tg.y;
    for (uint k = tid; k < 2048; k += 1024) {
        float2 X;
        if (k <= 1024) X = spec[(ulong(s) * MB_FREQS + k) * p.frames + t];
        else { X = spec[(ulong(s) * MB_FREQS + (2048 - k)) * p.frames + t]; X.y = -X.y; }
        if (k == 0 || k == 1024) X.y = 0.0f;
        buf[reverse_bits(k) >> 21] = X;
    }
    fft2048(buf, tw, tid, true);
    device float *dst = frames + (ulong(s) * p.frames + t) * 2048;
    for (uint k = tid; k < 2048; k += 1024) dst[k] = buf[k].x * (1.0f / 2048.0f) * win[k];
}

// overlap-add with window-square normalisation, trimmed by n_fft/2: out [2][out_len], out_len = hop * (frames - 1)
kernel void istft_ola(device const float *frames [[buffer(0)]], device const float *win [[buffer(1)]],
                      device float *out [[buffer(2)]], constant IstftP &p [[buffer(3)]],
                      uint2 gid [[thread_position_in_grid]]) {
    const uint n = gid.x, s = gid.y;
    if (n >= p.out_len) return;
    const int m = int(n) + 1024;
    const int t_hi = min(m / MB_HOP, int(p.frames) - 1);
    const int t_lo = m >= 2047 ? (m - 2047 + MB_HOP - 1) / MB_HOP : 0;
    float acc = 0.0f, env = 0.0f;
    for (int t = t_lo; t <= t_hi; ++t) {
        const int k = m - t * MB_HOP;
        const float w = win[k];
        acc += frames[(ulong(s) * p.frames + t) * 2048 + k];
        env += w * w;
    }
    out[ulong(s) * p.out_len + n] = env > 1e-11f ? acc / env : 0.0f;
}

// ---------------------------------------------------------------- band split: RMSNorm(band) + Linear(din -> 384)
#define BS_FB 8
kernel void band_split(device const float2 *spec [[buffer(0)]], device const uint *band_freqs [[buffer(1)]],
                       device const uint2 *band_info [[buffer(2)]], device const float *g [[buffer(3)]],
                       device const float *wt [[buffer(4)]], device const float *bias [[buffer(5)]],
                       device float *x [[buffer(6)]], constant BandP &p [[buffer(7)]],
                       uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float xs[BS_FB][520];
    threadgroup float red[BS_FB][12];
    threadgroup float inv[BS_FB];
    const uint b = tg.y, t0 = tg.x * BS_FB;
    const uint2 bi = band_info[b];               // (offset into band_freqs, freqs in band)
    const uint din = 4 * bi.y, ofs = 4 * bi.x;
    for (uint e = tid; e < BS_FB * din; e += 384) {
        const uint fr = e / din, j = e - fr * din, t = t0 + fr;
        float v = 0.0f;
        if (t < p.frames) {
            const uint k = j >> 2, s = (j >> 1) & 1, c = j & 1;
            const float2 z = spec[(ulong(s) * MB_FREQS + band_freqs[bi.x + k]) * p.frames + t];
            v = c ? z.y : z.x;
        }
        xs[fr][j] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint fr = 0; fr < BS_FB; ++fr) {
        float ss = 0.0f;
        for (uint j = tid; j < din; j += 384) ss += xs[fr][j] * xs[fr][j];
        ss = simd_sum(ss);
        if (lane == 0) red[fr][sg] = ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < BS_FB) {
        float ss = 0.0f;
        for (uint i = 0; i < 12; ++i) ss += red[tid][i];
        inv[tid] = 1.0f / max(sqrt(ss), 1e-12f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < BS_FB * din; e += 384) {
        const uint fr = e / din, j = e - fr * din;
        xs[fr][j] *= inv[fr] * g[ofs + j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint c = tid;
    float acc[BS_FB];
    for (uint fr = 0; fr < BS_FB; ++fr) acc[fr] = bias[b * MB_DIM + c];
    device const float *w = wt + ulong(ofs) * MB_DIM + c;
    for (uint j = 0; j < din; ++j) {
        const float wj = w[ulong(j) * MB_DIM];
        for (uint fr = 0; fr < BS_FB; ++fr) acc[fr] = fma(xs[fr][j], wj, acc[fr]);
    }
    for (uint fr = 0; fr < BS_FB; ++fr) {
        const uint t = t0 + fr;
        if (t < p.frames) x[(ulong(t) * MB_BANDS + b) * MB_DIM + c] = acc[fr];
    }
}

// ---------------------------------------------------------------- RMSNorm over 384, one simdgroup per row
// MODE 0: y(half) = norm(x) * g;  MODE 1: x = norm(x) * g in place;  MODE 2: both.
template <int MODE>
kernel void rmsnorm(device float *x [[buffer(0)]], device const float *g [[buffer(1)]], device half *y [[buffer(2)]],
                    constant NormP &p [[buffer(3)]], uint tg [[threadgroup_position_in_grid]],
                    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint row = tg * 4 + sg;
    if (row >= p.rows) return;
    device float4 *xr = (device float4 *)(x + ulong(row) * MB_DIM);
    float4 v[3];
    float ss = 0.0f;
    for (uint i = 0; i < 3; ++i) { v[i] = xr[lane + 32 * i]; ss += dot(v[i], v[i]); }
    ss = simd_sum(ss);
    const float inv = 1.0f / max(sqrt(ss), p.eps);
    device const float4 *gr = (device const float4 *)g;
    for (uint i = 0; i < 3; ++i) {
        const float4 o = v[i] * inv * gr[lane + 32 * i];
        if (MODE != 0) xr[lane + 32 * i] = o;
        if (MODE != 1) ((device half4 *)(y + ulong(row) * MB_DIM))[lane + 32 * i] = half4(o);
    }
}
template [[host_name("rmsnorm_h")]] kernel void rmsnorm<0>(device float *, device const float *, device half *, constant NormP &, uint, uint, uint);
template [[host_name("rmsnorm_f")]] kernel void rmsnorm<1>(device float *, device const float *, device half *, constant NormP &, uint, uint, uint);
template [[host_name("rmsnorm_fh")]] kernel void rmsnorm<2>(device float *, device const float *, device half *, constant NormP &, uint, uint, uint);


// transformer output norm fused with the next transformer's input norm:
// x = norm(x) * g_out (fp32, in place); y = norm(x) * g_next (fp16)
kernel void rmsnorm_chain(device float *x [[buffer(0)]], device const float *g_out [[buffer(1)]], device const float *g_next [[buffer(2)]],
                          device half *y [[buffer(3)]], constant NormP &p [[buffer(4)]], uint tg [[threadgroup_position_in_grid]],
                          uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint row = tg * 4 + sg;
    if (row >= p.rows) return;
    device float4 *xr = (device float4 *)(x + ulong(row) * MB_DIM);
    float4 v[3];
    float ss = 0.0f;
    for (uint i = 0; i < 3; ++i) { v[i] = xr[lane + 32 * i]; ss += dot(v[i], v[i]); }
    const float inv = 1.0f / max(sqrt(simd_sum(ss)), p.eps);
    device const float4 *go = (device const float4 *)g_out, *gn = (device const float4 *)g_next;
    float ss2 = 0.0f;
    for (uint i = 0; i < 3; ++i) { v[i] = v[i] * inv * go[lane + 32 * i]; xr[lane + 32 * i] = v[i]; ss2 += dot(v[i], v[i]); }
    const float inv2 = 1.0f / max(sqrt(simd_sum(ss2)), p.eps);
    for (uint i = 0; i < 3; ++i) ((device half4 *)(y + ulong(row) * MB_DIM))[lane + 32 * i] = half4(v[i] * inv2 * gn[lane + 32 * i]);
}


// residual add fused into the norms: x += d (fp16 increment); then MODE 0: y = norm(x) * g (fp16)
// MODE 1: x = norm(x) * g (in place) and y = norm(x) * g2 (fp16)   MODE 2: x = norm(x) * g and y = x (fp16)
template <int MODE>
kernel void rmsnorm_add(device float *x [[buffer(0)]], device const half *dlt [[buffer(1)]], device const float *g [[buffer(2)]],
                        device const float *g2 [[buffer(3)]], device half *y [[buffer(4)]], constant NormP &p [[buffer(5)]],
                        uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint row = tg * 4 + sg;
    if (row >= p.rows) return;
    device float4 *xr = (device float4 *)(x + ulong(row) * MB_DIM);
    device const half4 *dr = (device const half4 *)(dlt + ulong(row) * MB_DIM);
    float4 v[3];
    float ss = 0.0f;
    for (uint i = 0; i < 3; ++i) { v[i] = xr[lane + 32 * i] + float4(dr[lane + 32 * i]); ss += dot(v[i], v[i]); }
    const float inv = 1.0f / max(sqrt(simd_sum(ss)), p.eps);
    device const float4 *gr = (device const float4 *)g;
    device half4 *yr = (device half4 *)(y + ulong(row) * MB_DIM);
    if (MODE == 0) {
        for (uint i = 0; i < 3; ++i) { xr[lane + 32 * i] = v[i]; yr[lane + 32 * i] = half4(v[i] * inv * gr[lane + 32 * i]); }
        return;
    }
    float ss2 = 0.0f;
    for (uint i = 0; i < 3; ++i) { v[i] = v[i] * inv * gr[lane + 32 * i]; xr[lane + 32 * i] = v[i]; ss2 += dot(v[i], v[i]); }
    if (MODE == 2) { for (uint i = 0; i < 3; ++i) yr[lane + 32 * i] = half4(v[i]); return; }
    const float inv2 = 1.0f / max(sqrt(simd_sum(ss2)), p.eps);
    device const float4 *g2r = (device const float4 *)g2;
    for (uint i = 0; i < 3; ++i) yr[lane + 32 * i] = half4(v[i] * inv2 * g2r[lane + 32 * i]);
}
template [[host_name("rmsnorm_add_h")]] kernel void rmsnorm_add<0>(device float *, device const half *, device const float *, device const float *, device half *, constant NormP &, uint, uint, uint);
template [[host_name("rmsnorm_add_chain")]] kernel void rmsnorm_add<1>(device float *, device const half *, device const float *, device const float *, device half *, constant NormP &, uint, uint, uint);
template [[host_name("rmsnorm_add_fh")]] kernel void rmsnorm_add<2>(device float *, device const half *, device const float *, device const float *, device half *, constant NormP &, uint, uint, uint);

// bias-only fp16 GEMM (library-loaded bias)
kernel void gemm_bias_h(device half *A [[buffer(0)]], device half *B [[buffer(1)]], device half *C [[buffer(2)]],
                        device float *bias [[buffer(3)]], device const GroupEntry *groups [[buffer(4)]],
                        constant GemmP &p [[buffer(5)]], uint3 tg [[threadgroup_position_in_grid]]) {
    const GroupEntry ge = groups[tg.z];
    const int N = int(ge.N), c0 = int(tg.x) * 128, r0 = int(tg.y) * 64;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tA(A + ge.a_off, dextents<int32_t, 2>(p.K, p.M), array<int32_t, 2>{1, int(p.lda)});
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tB(B + ge.b_off, dextents<int32_t, 2>(N, p.K), array<int32_t, 2>{1, int(ge.ldb)});
    tensor<device float, dextents<int32_t, 2>, tensor_inline> tBias(bias + ge.bias_off, dextents<int32_t, 2>(N, p.M), array<int32_t, 2>{1, 0});
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tC(C + ge.c_off, dextents<int32_t, 2>(N, p.M), array<int32_t, 2>{1, int(ge.ldc)});
    constexpr auto d = matmul2d_descriptor(64, 128, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d, execution_simdgroups<4>> op;
    auto mA = tA.slice(0, r0); auto mB = tB.slice(c0, 0); auto mBias = tBias.slice(c0, r0); auto mC = tC.slice(c0, r0);
    auto cT = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    auto hT = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), half>();
    cT.load(mBias);
    op.run(mA, mB, cT);
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) hT[i] = half(cT[i]);
    hT.store(mC);
}

// gates[row][h] = sigmoid(xn[row] . Wg[h] + bg[h])
kernel void gates(device const half *xn [[buffer(0)]], device const float *wg [[buffer(1)]], device const float *bg [[buffer(2)]],
                  device float *out [[buffer(3)]], constant GateP &p [[buffer(4)]], uint tg [[threadgroup_position_in_grid]],
                  uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint row = tg * 4 + sg;
    if (row >= p.rows) return;
    float xv[12];
    for (uint i = 0; i < 12; ++i) xv[i] = float(xn[ulong(row) * MB_DIM + lane + 32 * i]);
    float r = 0.0f;
    for (uint h = 0; h < MB_HEADS; ++h) {
        float a = 0.0f;
        for (uint i = 0; i < 12; ++i) a = fma(xv[i], wg[h * MB_DIM + lane + 32 * i], a);
        a = simd_sum(a);
        if (lane == h) r = a;
    }
    if (lane < MB_HEADS) out[ulong(row) * MB_HEADS + lane] = 1.0f / (1.0f + exp(-(r + bg[lane])));
}

// ---------------------------------------------------------------- GEMM: C = epi(A[M,K] * B[K,N] + bias), 64x128 tiles
enum { EPI_HALF = 0, EPI_GELU = 1, EPI_TANH = 2, EPI_RESID = 3, EPI_F32 = 4 };

static inline float erf_as(float x) {   // Abramowitz-Stegun 7.1.26, |err| < 1.5e-7
    const float s = sign(x), a = fabs(x);
    const float t = 1.0f / (1.0f + 0.3275911f * a);
    const float y = 1.0f - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t * exp(-a * a);
    return s * y;
}

template <int EPI, bool BIAS>
kernel void gemm(device half *A [[buffer(0)]], device half *B [[buffer(1)]], device void *Cv [[buffer(2)]],
                 device const float *bias [[buffer(3)]], device const GroupEntry *groups [[buffer(4)]],
                 constant GemmP &p [[buffer(5)]], uint3 tg [[threadgroup_position_in_grid]]) {
    const GroupEntry ge = groups[tg.z];
    const int N = int(ge.N), c0 = int(tg.x) * 128, r0 = int(tg.y) * 64;
    if (c0 >= N) return;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tA(A + ge.a_off, dextents<int32_t, 2>(p.K, p.M), array<int32_t, 2>{1, int(p.lda)});
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tB(B + ge.b_off, dextents<int32_t, 2>(N, p.K), array<int32_t, 2>{1, int(ge.ldb)});
    constexpr auto d = matmul2d_descriptor(64, 128, static_cast<int>(dynamic_extent));
    matmul2d<d, execution_simdgroups<4>> op;
    auto mA = tA.slice(0, r0);
    auto mB = tB.slice(c0, 0);
    auto cT = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;
    op.run(mA, mB, cT);
    device const float *bi = bias + ge.bias_off;
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (!cT.is_valid_element(i)) continue;
        auto idx = cT.get_multidimensional_index(i);
        const int c = c0 + idx[0], r = r0 + idx[1];
        if (r >= int(p.M) || c >= N) continue;
        float v = cT[i];
        if (BIAS) v += bi[c];
        const ulong o = ulong(ge.c_off) + ulong(r) * ge.ldc + c;
        if (EPI == EPI_HALF) ((device half *)Cv)[o] = half(v);
        else if (EPI == EPI_GELU) ((device half *)Cv)[o] = half(0.5f * v * (1.0f + erf_as(v * 0.70710678118654752f)));
        else if (EPI == EPI_TANH) ((device half *)Cv)[o] = half(precise::tanh(v));
        else if (EPI == EPI_RESID) ((device float *)Cv)[o] += v;
        else ((device float *)Cv)[o] = v;
    }
}
#define GEMM(NAME, EPI, BIAS) template [[host_name(NAME)]] kernel void gemm<EPI, BIAS>(device half *, device half *, device void *, \
    device const float *, device const GroupEntry *, constant GemmP &, uint3);
GEMM("gemm_half", EPI_HALF, false)
GEMM("gemm_gelu", EPI_GELU, true)
GEMM("gemm_tanh", EPI_TANH, true)
GEMM("gemm_resid", EPI_RESID, false)
GEMM("gemm_resid_bias", EPI_RESID, true)
GEMM("gemm_f32_bias", EPI_F32, true)


// residual GEMM with library-ordered cooperative load/store: C(float) += A * B (+ bias)
template <bool BIAS>
kernel void gemm_resid_ls(device half *A [[buffer(0)]], device half *B [[buffer(1)]], device float *C [[buffer(2)]],
                          device const float *bias [[buffer(3)]], device const GroupEntry *groups [[buffer(4)]],
                          constant GemmP &p [[buffer(5)]], uint3 tg [[threadgroup_position_in_grid]]) {
    const GroupEntry ge = groups[tg.z];
    const int N = int(ge.N), c0 = int(tg.x) * 128, r0 = int(tg.y) * 64;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tA(A + ge.a_off, dextents<int32_t, 2>(p.K, p.M), array<int32_t, 2>{1, int(p.lda)});
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tB(B + ge.b_off, dextents<int32_t, 2>(N, p.K), array<int32_t, 2>{1, int(ge.ldb)});
    tensor<device float, dextents<int32_t, 2>, tensor_inline> tC(C + ge.c_off, dextents<int32_t, 2>(N, p.M), array<int32_t, 2>{1, int(ge.ldc)});
    constexpr auto d = matmul2d_descriptor(64, 128, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d, execution_simdgroups<4>> op;
    auto mA = tA.slice(0, r0);
    auto mB = tB.slice(c0, 0);
    auto mC = tC.slice(c0, r0);
    auto cT = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    cT.load(mC);
    if (BIAS) {
        #pragma unroll
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (!cT.is_valid_element(i)) continue;
            auto idx = cT.get_multidimensional_index(i);
            cT[i] += bias[ge.bias_off + c0 + idx[0]];
        }
    }
    op.run(mA, mB, cT);
    cT.store(mC);
}
template [[host_name("gemm_resid_ls")]] kernel void gemm_resid_ls<false>(device half *, device half *, device float *, device const float *, device const GroupEntry *, constant GemmP &, uint3);
template [[host_name("gemm_resid_bias_ls")]] kernel void gemm_resid_ls<true>(device half *, device half *, device float *, device const float *, device const GroupEntry *, constant GemmP &, uint3);


// fp16-output GEMMs with library stores: plain (direct op into fp16) and bias + GELU (epilogue in place, then store)
template <int EPI>
kernel void gemm_h_ls(device half *A [[buffer(0)]], device half *B [[buffer(1)]], device half *C [[buffer(2)]],
                      device const float *bias [[buffer(3)]], device const GroupEntry *groups [[buffer(4)]],
                      constant GemmP &p [[buffer(5)]], uint3 tg [[threadgroup_position_in_grid]]) {
    const GroupEntry ge = groups[tg.z];
    const int N = int(ge.N), c0 = int(tg.x) * 128, r0 = int(tg.y) * 64;
    if (c0 >= N) return;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tA(A + ge.a_off, dextents<int32_t, 2>(p.K, p.M), array<int32_t, 2>{1, int(p.lda)});
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tB(B + ge.b_off, dextents<int32_t, 2>(N, p.K), array<int32_t, 2>{1, int(ge.ldb)});
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tC(C + ge.c_off, dextents<int32_t, 2>(N, p.M), array<int32_t, 2>{1, int(ge.ldc)});
    constexpr auto d = matmul2d_descriptor(64, 128, static_cast<int>(dynamic_extent));
    matmul2d<d, execution_simdgroups<4>> op;
    auto mA = tA.slice(0, r0);
    auto mB = tB.slice(c0, 0);
    auto mC = tC.slice(c0, r0);
    if (EPI == EPI_HALF) { op.run(mA, mB, mC); return; }
    auto cT = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    auto hT = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), half>();
    op.run(mA, mB, cT);
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (!cT.is_valid_element(i)) continue;
        auto idx = cT.get_multidimensional_index(i);
        float v = cT[i] + bias[ge.bias_off + c0 + idx[0]];
        if (EPI == EPI_GELU) v = 0.5f * v * (1.0f + erf_as(v * 0.70710678118654752f));
        else if (EPI == EPI_TANH) v = precise::tanh(v);
        hT[i] = half(v);
    }
    hT.store(mC);
}
template [[host_name("gemm_half_ls")]] kernel void gemm_h_ls<EPI_HALF>(device half *, device half *, device half *, device const float *, device const GroupEntry *, constant GemmP &, uint3);
template [[host_name("gemm_gelu_ls")]] kernel void gemm_h_ls<EPI_GELU>(device half *, device half *, device half *, device const float *, device const GroupEntry *, constant GemmP &, uint3);
template [[host_name("gemm_tanh_ls")]] kernel void gemm_h_ls<EPI_TANH>(device half *, device half *, device half *, device const float *, device const GroupEntry *, constant GemmP &, uint3);


// GEMM epilogues with a library-loaded bias (row-broadcast view, stride 0) so the per-element loop has no index math
template <int EPI>
kernel void gemm_bl(device half *A [[buffer(0)]], device half *B [[buffer(1)]], device void *Cv [[buffer(2)]],
                    device float *bias [[buffer(3)]], device const GroupEntry *groups [[buffer(4)]],
                    constant GemmP &p [[buffer(5)]], uint3 tg [[threadgroup_position_in_grid]]) {
    const GroupEntry ge = groups[tg.z];
    const int N = int(ge.N), c0 = int(tg.x) * 128, r0 = int(tg.y) * 64;
    if (c0 >= N) return;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tA(A + ge.a_off, dextents<int32_t, 2>(p.K, p.M), array<int32_t, 2>{1, int(p.lda)});
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tB(B + ge.b_off, dextents<int32_t, 2>(N, p.K), array<int32_t, 2>{1, int(ge.ldb)});
    tensor<device float, dextents<int32_t, 2>, tensor_inline> tBias(bias + ge.bias_off, dextents<int32_t, 2>(N, p.M), array<int32_t, 2>{1, 0});
    constexpr auto d = matmul2d_descriptor(64, 128, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d, execution_simdgroups<4>> op;
    auto mA = tA.slice(0, r0);
    auto mB = tB.slice(c0, 0);
    auto mBias = tBias.slice(c0, r0);
    auto cT = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    if (EPI == EPI_RESID) {
        tensor<device float, dextents<int32_t, 2>, tensor_inline> tC((device float *)Cv + ge.c_off, dextents<int32_t, 2>(N, p.M), array<int32_t, 2>{1, int(ge.ldc)});
        auto mC = tC.slice(c0, r0);
        auto bT = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
        cT.load(mC);
        bT.load(mBias);
        #pragma unroll
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) cT[i] += bT[i];
        op.run(mA, mB, cT);
        cT.store(mC);
    } else {
        cT.load(mBias);
        op.run(mA, mB, cT);
        tensor<device half, dextents<int32_t, 2>, tensor_inline> tC((device half *)Cv + ge.c_off, dextents<int32_t, 2>(N, p.M), array<int32_t, 2>{1, int(ge.ldc)});
        auto mC = tC.slice(c0, r0);
        auto hT = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), half>();
        #pragma unroll
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            const float v = cT[i];
            hT[i] = half(EPI == EPI_GELU ? 0.5f * v * (1.0f + erf_as(v * 0.70710678118654752f)) : precise::tanh(v));
        }
        hT.store(mC);
    }
}
template [[host_name("gemm_gelu_bl")]] kernel void gemm_bl<EPI_GELU>(device half *, device half *, device void *, device float *, device const GroupEntry *, constant GemmP &, uint3);
template [[host_name("gemm_tanh_bl")]] kernel void gemm_bl<EPI_TANH>(device half *, device half *, device void *, device float *, device const GroupEntry *, constant GemmP &, uint3);
template [[host_name("gemm_resid_bias_bl")]] kernel void gemm_bl<EPI_RESID>(device half *, device half *, device void *, device float *, device const GroupEntry *, constant GemmP &, uint3);

// ---------------------------------------------------------------- attention: rotary + flash softmax + head gates
// Fragment layout of a 16x32 matmul2d destination on one simdgroup (validated in search-replay h3-attention-768):
// element i = f*8 + r*4 + j sits at row fm + r*8, column fn + f*16 + j.
static inline short2 frag_coord(ushort lane) {
    const short qid = short(lane >> 2);
    const short fm = (qid & 4) | short((lane >> 1) & 3);
    const short fn = short(((qid & 2) | short(lane & 1)) * 4);
    return short2(fn, fm);
}
constant constexpr ushort LDK = 72;
#define AT_WM 4

template <ushort FSTEP, typename T>
static inline void load_staged(thread T &dst, threadgroup const half *base) {
    #pragma clang loop unroll(full)
    for (ushort f = 0; f < 2; ++f)
        #pragma clang loop unroll(full)
        for (ushort r = 0; r < 2; ++r)
            *(thread half4 *)(&dst[f * 8 + r * 4]) = *(threadgroup const half4 *)(base + f * FSTEP + r * 8 * LDK);
}

static inline half2 rot_pair(half2 v, float2 cs) {
    const float a = float(v.x), b = float(v.y);
    return half2(half(a * cs.x - b * cs.y), half(b * cs.x + a * cs.y));
}

#define QKV_LD 1544
template <int TAG, int WM>
kernel void attention(device const half *qkv [[buffer(0)]], device const float *bg [[buffer(1)]],
                      device const float2 *rope [[buffer(2)]], device half *out [[buffer(3)]],
                      constant AttnP &p [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]],
                      ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]],
                      ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup half Ks[32 * LDK], Vs[32 * LDK];
    const short2 fc = frag_coord(lane);
    const uint head = tg.y, seq = tg.z;
    const int L = int(p.seq_len);
    const ulong base_row = ulong(seq) * p.seq_base_stride;
    const int q_i = int(tg.x) * (WM * 16) + int(sg) * 16 + fc.y;

    half qf[4][8];
    #pragma clang loop unroll(full)
    for (ushort r = 0; r < 2; ++r) {
        const int qi = min(q_i + r * 8, L - 1);
        device const half *src = qkv + (base_row + ulong(qi) * p.seq_stride_rows) * QKV_LD + head * 64 + fc.x;
        device const float2 *cs = rope + qi * 32;
        #pragma clang loop unroll(full)
        for (ushort id = 0; id < 4; ++id) {
            const half4 v = *(device const half4 *)(src + id * 16);
            const ushort pr = (id * 16 + fc.x) >> 1;
            const half2 a = rot_pair(v.xy, cs[pr]), b = rot_pair(v.zw, cs[pr + 1]);
            qf[id][r * 4 + 0] = a.x; qf[id][r * 4 + 1] = a.y; qf[id][r * 4 + 2] = b.x; qf[id][r * 4 + 3] = b.y;
        }
    }
    float o[2][16];
    #pragma clang loop unroll(full)
    for (ushort d = 0; d < 2; ++d)
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < 16; ++i) o[d][i] = 0.0f;
    float mrow[2] = {-FLT_MAX, -FLT_MAX}, lrow[2] = {0.0f, 0.0f};
    threadgroup const half *kl = Ks + fc.y * LDK + fc.x, *vl = Vs + fc.y * LDK + fc.x;

    constexpr auto desc_qk = matmul2d_descriptor(16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_qk, execution_simdgroup> op_qk;
    constexpr auto desc_pv = matmul2d_descriptor(16, 32, 16, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_pv, execution_simdgroup> op_pv;

    for (int k0 = 0; k0 < L; k0 += 32) {
        // stage 32 keys (rotated) and values: 128 threads x 16 halves each
        for (ushort e = tid; e < 256; e += WM * 32) {   // 32 keys x 8 groups of 8 dims
            const ushort row = e >> 3, col = (e & 7) * 8;
            const int ki = min(k0 + int(row), L - 1);
            device const half *src = qkv + (base_row + ulong(ki) * p.seq_stride_rows) * QKV_LD + head * 64 + col;
            device const float2 *cs = rope + ki * 32 + (col >> 1);
            const half4 a = *(device const half4 *)(src + 512), b = *(device const half4 *)(src + 512 + 4);
            *(threadgroup half4 *)(Ks + row * LDK + col) = half4(rot_pair(a.xy, cs[0]), rot_pair(a.zw, cs[1]));
            *(threadgroup half4 *)(Ks + row * LDK + col + 4) = half4(rot_pair(b.xy, cs[2]), rot_pair(b.zw, cs[3]));
            *(threadgroup uint4 *)(Vs + row * LDK + col) = *(device const uint4 *)(src + 1024);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto ca = op_qk.get_left_input_cooperative_tensor<half, half, float>();
        auto cb = op_qk.get_right_input_cooperative_tensor<half, half, float>();
        auto cc = op_qk.get_destination_cooperative_tensor<
            mpp::tensor_ops::__tensor_ops_detail::__remove_addrspace_t<decltype(ca)>,
            mpp::tensor_ops::__tensor_ops_detail::__remove_addrspace_t<decltype(cb)>, float>();
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < 16; ++i) cc[i] = 0.0f;
        #pragma clang loop unroll(full)
        for (ushort id = 0; id < 4; ++id) {
            *(thread half4 *)(&ca[0]) = *(thread const half4 *)(&qf[id][0]);
            *(thread half4 *)(&ca[4]) = *(thread const half4 *)(&qf[id][4]);
            load_staged<16 * LDK>(cb, kl + id * 16);
            op_qk.run(ca, cb, cc);
        }
        float s[16];
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < 16; ++i) s[i] = cc[i] * p.scale_log2;
        if (k0 + 32 > L) {
            #pragma clang loop unroll(full)
            for (ushort i = 0; i < 16; ++i)
                if (k0 + (i >> 3) * 16 + fc.x + (i & 3) >= L) s[i] = -FLT_MAX;
        }
        float factor[2];
        #pragma clang loop unroll(full)
        for (ushort r = 0; r < 2; ++r) {
            float mx = mrow[r];
            #pragma clang loop unroll(full)
            for (ushort f = 0; f < 2; ++f)
                #pragma clang loop unroll(full)
                for (ushort j = 0; j < 4; ++j) mx = max(mx, s[f * 8 + r * 4 + j]);
            mx = max(mx, simd_shuffle_xor(mx, ushort(1)));
            mx = max(mx, simd_shuffle_xor(mx, ushort(8)));
            factor[r] = exp2(mrow[r] - mx);
            mrow[r] = mx;
            float sum = 0.0f;
            #pragma clang loop unroll(full)
            for (ushort f = 0; f < 2; ++f)
                #pragma clang loop unroll(full)
                for (ushort j = 0; j < 4; ++j) {
                    const ushort i = f * 8 + r * 4 + j;
                    s[i] = exp2(s[i] - mx);
                    sum += s[i];
                }
            sum += simd_shuffle_xor(sum, ushort(1));
            sum += simd_shuffle_xor(sum, ushort(8));
            lrow[r] = lrow[r] * factor[r] + sum;
        }
        #pragma clang loop unroll(full)
        for (ushort d = 0; d < 2; ++d) {
            *(thread float4 *)&o[d][0] *= factor[0]; *(thread float4 *)&o[d][4] *= factor[1];
            *(thread float4 *)&o[d][8] *= factor[0]; *(thread float4 *)&o[d][12] *= factor[1];
        }
        auto pa = op_pv.get_left_input_cooperative_tensor<float, half, float>();
        auto pb = op_pv.get_right_input_cooperative_tensor<float, half, float>();
        auto pc = op_pv.get_destination_cooperative_tensor<
            mpp::tensor_ops::__tensor_ops_detail::__remove_addrspace_t<decltype(pa)>,
            mpp::tensor_ops::__tensor_ops_detail::__remove_addrspace_t<decltype(pb)>, float>();
        #pragma clang loop unroll(full)
        for (ushort d = 0; d < 2; ++d) {
            #pragma clang loop unroll(full)
            for (ushort i = 0; i < 16; i += 4) *(thread float4 *)(&pc[i]) = *(thread const float4 *)(&o[d][i]);
            #pragma clang loop unroll(full)
            for (ushort kc = 0; kc < 2; ++kc) {
                *(thread float4 *)(&pa[0]) = *(thread const float4 *)(&s[kc * 8 + 0]);
                *(thread float4 *)(&pa[4]) = *(thread const float4 *)(&s[kc * 8 + 4]);
                load_staged<16>(pb, vl + kc * 16 * LDK + d * 32);
                op_pv.run(pa, pb, pc);
            }
            #pragma clang loop unroll(full)
            for (ushort i = 0; i < 16; i += 4) *(thread float4 *)(&o[d][i]) = *(thread const float4 *)(&pc[i]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma clang loop unroll(full)
    for (ushort r = 0; r < 2; ++r) {
        const int qi = q_i + r * 8;
        if (qi >= L) continue;
        const ulong row = base_row + ulong(qi) * p.seq_stride_rows;
        const float gl = float(qkv[row * QKV_LD + 1536 + head]) + bg[head];
        const float sc = 1.0f / ((1.0f + exp(-gl)) * lrow[r]);
        device half *dst = out + row * MB_INNER + head * 64 + fc.x;
        #pragma clang loop unroll(full)
        for (ushort d = 0; d < 2; ++d)
            #pragma clang loop unroll(full)
            for (ushort f = 0; f < 2; ++f) {
                const ushort b = f * 8 + r * 4;
                *(device half4 *)(dst + d * 32 + f * 16) = half4(float4(o[d][b], o[d][b + 1], o[d][b + 2], o[d][b + 3]) * sc);
            }
    }
}

template [[host_name("attention")]] kernel void attention<0, 4>(device const half *, device const float *, device const float2 *, device half *, constant AttnP &, uint3, ushort, ushort, ushort);
template [[host_name("attention_w8")]] kernel void attention<0, 8>(device const half *, device const float *, device const float2 *, device half *, constant AttnP &, uint3, ushort, ushort, ushort);
template [[host_name("attention_freq")]] kernel void attention<1, 4>(device const half *, device const float *, device const float2 *, device half *, constant AttnP &, uint3, ushort, ushort, ushort);

// ---------------------------------------------------------------- masks: GLU, average over bands, apply to the STFT
// ftab[f] = up to 2 entries (a column of band output for freq k at s=0 re, band din); P [frames][total_out]
kernel void mask_apply(device const float *P [[buffer(0)]], device const float2 *spec [[buffer(1)]],
                       device const int2 *ftab [[buffer(2)]], device float2 *Y [[buffer(3)]],
                       constant MaskP &p [[buffer(4)]], uint3 gid [[thread_position_in_grid]]) {
    const uint t = gid.x, f = gid.y, s = gid.z;
    if (t >= p.frames) return;
    device const float *row = P + ulong(t) * p.total_out;
    float2 m = 0.0f;
    float cnt = 0.0f;
    for (uint e = 0; e < 2; ++e) {
        const int2 ent = ftab[f * 2 + e];
        if (ent.x < 0) continue;
        const int a = ent.x + int(s) * 2;
        const float are = row[a], aim = row[a + 1], gre = row[a + ent.y], gim = row[a + 1 + ent.y];
        m += float2(are / (1.0f + exp(-gre)), aim / (1.0f + exp(-gim)));
        cnt += 1.0f;
    }
    m /= max(cnt, 1e-8f);
    const ulong o = (ulong(s) * MB_FREQS + f) * p.frames + t;
    const float2 z = spec[o];
    Y[o] = float2(z.x * m.x - z.y * m.y, z.x * m.y + z.y * m.x);
}
