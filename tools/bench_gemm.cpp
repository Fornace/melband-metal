// GEMM probe: TFLOP/s of matmul2d variants on kim's projection shapes, plus a sampled correctness check.
#include "../host/gpu.h"
#include <cmath>
#include <cstdio>
#include <random>
#include <string>

struct GemmP { uint32_t M, N, K, lda, ldb, ldc; };

static float h2f(uint16_t h) { _Float16 x; memcpy(&x, &h, 2); return float(x); }
static uint16_t f2h(float f) { _Float16 x = (_Float16)f; uint16_t h; memcpy(&h, &x, 2); return h; }

int main(int argc, char **argv) {
    Gpu g(argc > 1 ? argv[1] : "build/bench_gemm.metallib");
    std::mt19937 rng(1);
    std::normal_distribution<float> nd(0.f, 1.f);
    struct Shape { uint32_t M, K, N; const char *what; };
    Shape shapes[] = {{66060, 384, 1536, "qkv/ff1"}, {66060, 1536, 384, "ff2"}, {66060, 512, 384, "out"}, {1101, 1536, 1536, "mask mid (1 band)"}};
    const char *tiles[][3] = {{"64x32", "4", "64"}, {"64x64", "4", "64"}, {"128x64", "4", "128"}, {"128x64", "8", "128"},
                              {"128x128", "8", "128"}, {"64x128", "4", "64"}};
    for (auto &s : shapes) {
        Buf A = g.alloc(size_t(s.M) * s.K * 2), B = g.alloc(size_t(s.K) * s.N * 2), C = g.alloc(size_t(s.M) * s.N * 4),
            H = g.alloc(size_t(s.M) * s.N * 2), bias = g.alloc(s.N * 4);
        auto *a = A.as<uint16_t>(); auto *b = B.as<uint16_t>();
        for (size_t i = 0; i < size_t(s.M) * s.K; ++i) a[i] = f2h(nd(rng) * 0.5f);
        for (size_t i = 0; i < size_t(s.K) * s.N; ++i) b[i] = f2h(nd(rng) * 0.05f);
        for (uint32_t i = 0; i < s.N; ++i) bias.as<float>()[i] = 0.f;
        GemmP p{s.M, s.N, s.K, s.K, s.N, s.N};
        const double flop = 2.0 * s.M * s.N * s.K;
        for (auto &t : tiles) {
            int tm = std::stoi(t[0]), tn = std::stoi(std::string(t[0]).substr(std::string(t[0]).find('x') + 1)), sg = std::stoi(t[1]);
            MTL::Size grid((s.N + tn - 1) / tn, (s.M + tm - 1) / tm, 1), thr(32 * sg, 1, 1);
            for (int variant = 0; variant < 2; ++variant) {
                std::string fn = std::string(variant ? "probe_coop_" : "probe_direct_") + t[0] + "_" + t[1];
                const int reps = s.M > 10000 ? 20 : 200;
                double best = 1e9;
                for (int trial = 0; trial < 4; ++trial) {
                    g.begin();
                    for (int r = 0; r < reps; ++r) {
                        if (variant) g.dispatch(fn, {A, B, H, bias}, p, grid, thr);
                        else g.dispatch(fn, {A, B, C}, p, grid, thr);
                    }
                    double sec = g.end_wait();
                    if (trial) best = std::min(best, sec / reps);
                }
                // sampled check against fp64 on a few outputs
                double maxrel = 0;
                for (int k = 0; k < 16; ++k) {
                    uint32_t r = (k * 7919u) % s.M, c = (k * 104729u) % s.N;
                    double ref = 0;
                    for (uint32_t j = 0; j < s.K; ++j) ref += double(h2f(a[size_t(r) * s.K + j])) * h2f(b[size_t(j) * s.N + c]);
                    double got = variant ? h2f(H.as<uint16_t>()[size_t(r) * s.N + c]) : C.as<float>()[size_t(r) * s.N + c];
                    maxrel = std::max(maxrel, std::fabs(got - ref) / (std::fabs(ref) + 1e-2));
                }
                printf("%-18s M=%u K=%u N=%u  %-24s %7.3f ms  %6.1f TFLOP/s  maxrel %.1e\n", s.what, s.M, s.K, s.N, fn.c_str(),
                       best * 1e3, flop / best / 1e12, maxrel);
            }
        }
    }
    return 0;
}
