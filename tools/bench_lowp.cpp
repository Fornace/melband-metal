#include "../host/gpu.h"
#include <cstdio>
#include <string>
struct GemmP { uint32_t M, N, K, lda, ldb, ldc; };
int main() {
    Gpu g("build/bench_gemm.metallib");
    struct S { uint32_t M, K, N; } shapes[] = {{66060, 384, 1536}, {66060, 1536, 384}};
    for (auto s : shapes) {
        Buf A = g.alloc(size_t(s.M) * s.K * 2), B = g.alloc(size_t(s.K) * s.N * 2), C = g.alloc(size_t(s.M) * s.N * 4);
        for (size_t i = 0; i < A.size; ++i) A.as<uint8_t>()[i] = uint8_t((i * 37) & 0x33);
        for (size_t i = 0; i < B.size; ++i) B.as<uint8_t>()[i] = uint8_t((i * 11) & 0x33);
        GemmP p{s.M, s.N, s.K, s.K, s.N, s.N};
        for (const char *fn : {"probe_hh_64x128_4", "probe_i8h_64x128_4", "probe_fp8_64x128_4", "probe_fp4_64x128_4", "probe_h_i4_64x128_4"}) {
            MTL::Size grid((s.N + 127) / 128, (s.M + 63) / 64, 1), thr(128, 1, 1);
            double best = 1e9;
            try {
                for (int t = 0; t < 4; ++t) { g.begin(); for (int r = 0; r < 20; ++r) g.dispatch(fn, {A, B, C}, p, grid, thr); double sec = g.end_wait() / 20; if (t) best = std::min(best, sec); }
                printf("M=%u K=%u N=%u %-22s %.3f ms %6.1f T(FL)OP/s\n", s.M, s.K, s.N, fn, best * 1e3, 2.0 * s.M * s.N * s.K / best / 1e12);
            } catch (std::exception &e) { printf("%s: %s\n", fn, e.what()); }
        }
    }
}
