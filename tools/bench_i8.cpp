// int8 and relaxed fp16 matmul2d throughput on kim's largest projection shapes.
#include "../host/gpu.h"
#include <cstdio>
#include <string>
struct GemmP { uint32_t M, N, K, lda, ldb, ldc; };
int main() {
    Gpu g("build/bench_gemm.metallib");
    struct S { uint32_t M, K, N; } shapes[] = {{66060, 384, 1536}, {66060, 1536, 384}};
    for (auto s : shapes) {
        Buf A = g.alloc(size_t(s.M) * s.K * 2), B = g.alloc(size_t(s.K) * s.N * 2), C = g.alloc(size_t(s.M) * s.N * 4);
        for (size_t i = 0; i < size_t(s.M) * s.K * 2; ++i) A.as<uint8_t>()[i] = uint8_t((i * 37) & 0x3f);
        for (size_t i = 0; i < size_t(s.K) * s.N * 2; ++i) B.as<uint8_t>()[i] = uint8_t((i * 11) & 0x3f);
        GemmP p{s.M, s.N, s.K, s.K, s.N, s.N};
        const char *names[][2] = {{"probe_relaxed_64x128_4", "64x128x4"}, {"probe_i8_64x128_4", "64x128x4"}, {"probe_i8_128x128_4", "128x128x4"}, {"probe_i8_128x128_8", "128x128x8"}};
        for (auto &n : names) {
            std::string fn = n[0];
            int tm = fn.find("128x128") != std::string::npos ? 128 : 64, sg = fn.back() - '0';
            MTL::Size grid((s.N + 127) / 128, (s.M + tm - 1) / tm, 1), thr(32 * sg, 1, 1);
            double best = 1e9;
            for (int trial = 0; trial < 4; ++trial) {
                g.begin();
                for (int r = 0; r < 20; ++r) g.dispatch(fn, {A, B, C}, p, grid, thr);
                double sec = g.end_wait() / 20;
                if (trial) best = std::min(best, sec);
            }
            printf("M=%u K=%u N=%u %-24s %.3f ms %6.1f T(FL)OP/s\n", s.M, s.K, s.N, fn.c_str(), best * 1e3, 2.0 * s.M * s.N * s.K / best / 1e12);
        }
    }
}
