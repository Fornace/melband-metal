// melband: Kim Mel-Band RoFormer vocal separation, native C++20 + Metal 4.1 (Fornace).
//   melband separate IN.wav OUT.wav [--weights W] [--metallib M]   vocals of a 44.1 kHz mix, stereo float WAV
//   melband taps TAPS.safetensors                                  stage-by-stage parity vs PyTorch fp32 taps
//   melband profile TAPS.safetensors                               per-kernel GPU times on one 11 s chunk
#include "gpu.h"
#include "kim.h"
#include "safetensors.h"
#include "wav.h"
#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mach-o/dyld.h>
#include <string>
#include <unistd.h>
#include <vector>

static std::string home() { const char *h = getenv("HOME"); return h ? h : "."; }
static std::string exe_dir() {   // real directory of this executable (works through PATH symlinks)
    char buf[PATH_MAX], real[PATH_MAX];
    uint32_t n = sizeof(buf);
    if (_NSGetExecutablePath(buf, &n) != 0 || !realpath(buf, real)) return ".";
    std::string s = real;
    return s.substr(0, s.find_last_of('/'));
}
static std::string first_readable(std::initializer_list<std::string> c) {
    for (const auto &p : c) if (!p.empty() && access(p.c_str(), R_OK) == 0) return p;
    return *c.begin();
}

struct Args {
    std::string weights, metallib;
    std::vector<std::string> pos;
};

static Args parse(int argc, char **argv) {
    Args a;
    const char *env = getenv("MELBAND_WEIGHTS");
    a.weights = first_readable({env ? env : "", exe_dir() + "/../models/weights.safetensors",
                                home() + "/Models/kim-vocals-current/models/weights.safetensors",
                                home() + "/Models/kim-melband-vocals/weights.safetensors"});
    a.metallib = exe_dir() + "/melband.metallib";
    for (int i = 1; i < argc; ++i) {
        std::string s = argv[i];
        if (s == "--weights" && i + 1 < argc) a.weights = argv[++i];
        else if (s == "--metallib" && i + 1 < argc) a.metallib = argv[++i];
        else a.pos.push_back(s);
    }
    return a;
}

static void compare(const char *name, const float *ref, const float *got, size_t n) {
    double se = 0, sr = 0, maxabs = 0;
    size_t bad = 0;
    for (size_t i = 0; i < n; ++i) {
        const double d = double(got[i]) - ref[i];
        if (!std::isfinite(got[i])) ++bad;
        se += d * d;
        sr += double(ref[i]) * ref[i];
        maxabs = std::max(maxabs, std::fabs(d));
    }
    printf("%-14s n=%-10zu snr %7.2f dB  max|d| %.3e  rel-l2 %.3e  nonfinite %zu\n", name, n, 10 * std::log10(sr / std::max(se, 1e-300)),
           maxabs, std::sqrt(se / std::max(sr, 1e-300)), bad);
}

static int cmd_taps(const Args &a) {
    Gpu g(a.metallib);
    Kim kim(g, a.weights);
    SafeTensors taps(a.pos.at(1));
    const StTensor &in = taps.get("input");
    const uint32_t len = uint32_t(in.shape[1]);
    std::vector<float> out, tmp;
    auto tap = [&](const std::string &name) {
        const uint32_t T = kim.frames, rows = T * MB_BANDS;
        if (name == "stft") compare("stft", taps.f32("stft"), kim.spec.as<float>(), size_t(2) * MB_FREQS * T * 2);
        else if (name == "band_split") compare("band_split", taps.f32("band_split"), kim.x.as<float>(), size_t(rows) * MB_DIM);
        else if (name.rfind("layer", 0) == 0) {
            const float *ref = taps.f32(name);
            if (name.find(".time") != std::string::npos) {           // ref [60][T][384] -> ours [T][60][384]
                tmp.resize(size_t(rows) * MB_DIM);
                for (uint32_t f = 0; f < MB_BANDS; ++f)
                    for (uint32_t t = 0; t < T; ++t)
                        std::memcpy(&tmp[(size_t(t) * MB_BANDS + f) * MB_DIM], ref + (size_t(f) * T + t) * MB_DIM, MB_DIM * 4);
                compare(name.c_str(), tmp.data(), kim.x.as<float>(), tmp.size());
            } else compare(name.c_str(), ref, kim.x.as<float>(), size_t(rows) * MB_DIM);
        } else if (name == "mask") {                                   // GLU of our pre-GLU columns, band by band
            const uint32_t ti = kim.total_in;
            tmp.resize(size_t(T) * ti);
            const float *P = kim.pglu.as<float>();
            for (uint32_t t = 0; t < T; ++t)
                for (int b = 0; b < MB_BANDS; ++b) {
                    const uint32_t din = 4 * kim.band_nf[b], off = kim.band_off[b];
                    for (uint32_t j = 0; j < din; ++j) {
                        const float av = P[size_t(t) * 2 * ti + 2 * off + j], gv = P[size_t(t) * 2 * ti + 2 * off + din + j];
                        tmp[size_t(t) * ti + off + j] = av / (1.0f + std::exp(-gv));
                    }
                }
            compare("mask", taps.f32("mask"), tmp.data(), tmp.size());
        }
    };
    kim.forward(taps.f32("input"), len, out, tap);
    compare("output", taps.f32("output"), out.data(), out.size());
    return 0;
}

static int cmd_profile(const Args &a) {
    Gpu g(a.metallib);
    Kim kim(g, a.weights);
    SafeTensors taps(a.pos.at(1));
    const uint32_t len = uint32_t(taps.get("input").shape[1]);
    std::vector<float> out;
    for (int i = 0; i < 2; ++i) kim.forward(taps.f32("input"), len, out);
    std::vector<double> ts;
    for (int i = 0; i < 10; ++i) ts.push_back(kim.forward(taps.f32("input"), len, out));
    std::sort(ts.begin(), ts.end());
    g.profile = true;
    kim.forward(taps.f32("input"), len, out);
    double tot = 0;
    std::vector<std::pair<double, std::string>> v;
    for (auto &kv : g.prof) { v.push_back({kv.second.second, kv.first}); tot += kv.second.second; }
    std::sort(v.rbegin(), v.rend());
    printf("one chunk, plain forward min %.1f median %.1f ms (10 runs); per-dispatch commits sum %.1f ms\n", ts[0] * 1e3, ts[5] * 1e3, tot * 1e3);
    for (auto &e : v) printf("  %-16s %4d calls %8.2f ms  %5.1f%%\n", e.second.c_str(), g.prof[e.second].first, e.first * 1e3, 100 * e.first / tot);
    return 0;
}

// audio-separator MDXC path for kim: peak-normalise to 0.9, chunks of 485100 with step = chunk, tail chunk at
// len - chunk, Hamming-weighted average where chunks overlap, peak-normalise the vocals to 0.9.
static int cmd_separate(const Args &a) {
    auto t0 = std::chrono::steady_clock::now();
    Gpu g(a.metallib);
    Kim kim(g, a.weights);
    auto t1 = std::chrono::steady_clock::now();
    Wav w = read_wav(a.pos.at(1));
    if (w.rate != 44100) { fprintf(stderr, "expected 44100 Hz, got %u\n", w.rate); return 1; }
    const size_t L = w.frames();
    std::vector<float> mix(2 * L);
    for (size_t i = 0; i < L; ++i) {
        mix[i] = w.data[i * w.channels];
        mix[L + i] = w.data[i * w.channels + (w.channels > 1 ? 1 : 0)];
    }
    float peak = 0;
    for (float v : mix) peak = std::max(peak, std::fabs(v));
    if (peak > 0.9f) for (float &v : mix) v *= 0.9f / peak;

    const size_t C = Kim::kChunk, step = C;
    std::vector<size_t> starts;
    for (size_t off = 0; off < L; off += step) {
        if (off + C >= L) {
            const size_t tail = L > C ? L - C : 0;
            if (starts.empty() || starts.back() != tail) starts.push_back(tail);
            break;
        }
        starts.push_back(off);
    }
    std::vector<double> win(C);
    for (size_t i = 0; i < C; ++i) win[i] = 0.54 - 0.46 * std::cos(2.0 * M_PI * double(i) / double(C - 1));   // scipy hamming, sym
    std::vector<double> res(2 * L, 0.0), cnt(L, 0.0);
    std::vector<float> part, out;
    double gpu_s = 0;
    for (size_t st : starts) {
        const size_t len = std::min(C, L - st);
        part.resize(2 * len);
        std::memcpy(part.data(), &mix[st], len * 4);
        std::memcpy(part.data() + len, &mix[L + st], len * 4);
        gpu_s += kim.forward(part.data(), uint32_t(len), out);
        const size_t olen = kim.out_len, safe = std::min({len, olen, C});
        for (size_t i = 0; i < safe; ++i) {
            res[st + i] += out[i] * win[i];
            res[L + st + i] += out[olen + i] * win[i];
            cnt[st + i] += win[i];
        }
    }
    Wav o;
    o.rate = 44100;
    o.channels = 2;
    o.data.resize(2 * L);
    float vpeak = 0;
    for (size_t i = 0; i < L; ++i) {
        const double c = std::max(cnt[i], 1e-10);
        o.data[2 * i] = float(res[i] / c);
        o.data[2 * i + 1] = float(res[L + i] / c);
        vpeak = std::max({vpeak, std::fabs(o.data[2 * i]), std::fabs(o.data[2 * i + 1])});
    }
    if (vpeak > 0.9f) for (float &v : o.data) v *= 0.9f / vpeak;
    write_wav(a.pos.at(2), o);
    auto t2 = std::chrono::steady_clock::now();
    const double audio_min = double(L) / 44100.0 / 60.0;
    const double load_s = std::chrono::duration<double>(t1 - t0).count(), total_s = std::chrono::duration<double>(t2 - t0).count();
    fprintf(stderr, "melband: %.1f s audio, %zu chunks, load %.2f s, gpu %.3f s, total %.2f s, %.2f s per audio minute (%.2f without load)\n",
            L / 44100.0, starts.size(), load_s, gpu_s, total_s, total_s / audio_min, (total_s - load_s) / audio_min);
    return 0;
}

int main(int argc, char **argv) {
    NS::AutoreleasePool *pool = NS::AutoreleasePool::alloc()->init();
    int rc = 2;
    try {
        Args a = parse(argc, argv);
        if (a.pos.size() == 3 && a.pos[0] == "separate") rc = cmd_separate(a);
        else if (a.pos.size() == 2 && a.pos[0] == "taps") rc = cmd_taps(a);
        else if (a.pos.size() == 2 && a.pos[0] == "profile") rc = cmd_profile(a);
        else fprintf(stderr, "usage: melband separate IN.wav OUT.wav [--weights W] [--metallib M]\n"
                             "       melband taps|profile TAPS.safetensors\n");
    } catch (const std::exception &e) {
        fprintf(stderr, "melband: %s\n", e.what());
        rc = 1;
    }
    pool->release();
    return rc;
}
