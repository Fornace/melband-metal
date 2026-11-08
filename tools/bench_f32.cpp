#include "../host/gpu.h"
#include <cstdio>
struct GemmP { uint32_t M, N, K, lda, ldb, ldc; };
int main() {
    Gpu g("build/bench_gemm.metallib");
    const uint32_t M = 2005, K = 1764, N = 1766;
    Buf A = g.alloc(size_t(M) * K * 4), B = g.alloc(size_t(K) * N * 4), C = g.alloc(size_t(M) * N * 4);
    for (size_t i = 0; i < size_t(M) * K; ++i) A.as<float>()[i] = float((i * 37) % 101) * 0.01f;
    for (size_t i = 0; i < size_t(K) * N; ++i) B.as<float>()[i] = float((i * 11) % 103) * 0.01f;
    GemmP p{M, N, K, K, N, N};
    for (const char *fn : {"probe_ff_64x128_4", "probe_ff_64x64_4"}) {
        const int tn = fn[12] == '1' ? 128 : 64;
        double best = 1e9;
        for (int t = 0; t < 5; ++t) { g.begin(); g.dispatch(fn, {A, B, C}, p, MTL::Size((N + tn - 1) / tn, (M + 63) / 64, 1), MTL::Size(128, 1, 1)); double s = g.end_wait(); if (t) best = std::min(best, s); }
        double ref = 0; for (uint32_t k = 0; k < K; ++k) ref += double(A.as<float>()[k]) * B.as<float>()[size_t(k) * N + 5];
        printf("%s: %.3f ms, %.1f TFLOP/s, C[0][5] %.6f ref %.6f\n", fn, best * 1e3, 2.0 * M * N * K / best / 1e12, C.as<float>()[5], ref);
    }
}
