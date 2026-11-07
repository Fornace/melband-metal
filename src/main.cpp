// melband: Kim Mel-Band RoFormer vocal separation on Metal 4.
//   melband separate IN.wav OUT.wav [--weights W] [--metallib M]
//   melband taps TAPS.safetensors [--weights W] [--metallib M]     parity against PyTorch fp32 taps
#include "gpu.h"
#include "kim.h"
#include "reuse.h"
#include "safetensors.h"
#include "wav.h"
#include <algorithm>
#include <thread>
#include <memory>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

static std::string home() { const char *h = getenv("HOME"); return h ? h : "."; }

struct Args {
    std::string weights = home() + "/Models/kim-melband-vocals/weights.safetensors";
    std::string metallib;
    std::string reuse_weights = home() + "/works/reference/NVIDIA-NemotronLabs-RE-USE-laughter/model.safetensors";
    double hop = 0.5;
    std::vector<std::string> pos;
};

static Args parse(int argc, char **argv) {
    Args a;
    std::string exe = argv[0];
    a.metallib = exe.substr(0, exe.find_last_of('/') + 1) + "melband.metallib";
    for (int i = 1; i < argc; ++i) {
        std::string s = argv[i];
        if (s == "--weights" && i + 1 < argc) a.weights = argv[++i];
        else if (s == "--metallib" && i + 1 < argc) a.metallib = argv[++i];
        else if (s == "--reuse-weights" && i + 1 < argc) a.reuse_weights = argv[++i];
        else if (s == "--hop" && i + 1 < argc) a.hop = std::stod(argv[++i]);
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
    const double plain = 3 * ts[5];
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

// padded NHWC half map [(h + halo) * Wp + w + 1][64] vs reference NCHW float [64][H][W]
static void compare_map(const char *name, const float *ref, const Buf &b, uint32_t H, uint32_t W, uint32_t Wp, uint32_t halo, uint32_t col0) {
    std::vector<float> got(size_t(64) * H * W);
    const _Float16 *s = b.as<_Float16>();
    for (uint32_t c = 0; c < 64; ++c)
        for (uint32_t h = 0; h < H; ++h)
            for (uint32_t w = 0; w < W; ++w) got[(size_t(c) * H + h) * W + w] = float(s[((size_t(h) + halo) * Wp + w + col0) * 64 + c]);
    compare(name, ref, got.data(), got.size());
}

static int cmd_reuse_taps(const Args &a) {
    Gpu g(a.metallib);
    ReUse ru(g, a.reuse_weights);
    SafeTensors taps(a.pos.at(1));
    const StTensor &in = taps.get("input");
    std::vector<float> out, tmp;
    auto tap = [&](const std::string &name) {
        const uint32_t T = ru.frames, H = T + 2, W = RU_F + 2, T2 = ru.T2, F2 = ru.F2;
        if (name == "stft") {
            tmp.resize(size_t(RU_F) * T);
            for (uint32_t f = 0; f < RU_F; ++f) for (uint32_t t = 0; t < T; ++t) tmp[size_t(f) * T + t] = ru.feat.as<float>()[(size_t(t) * W + f) * 2];
            compare("stft.mag", taps.f32("stft.mag"), tmp.data(), tmp.size());
            for (uint32_t f = 0; f < RU_F; ++f) for (uint32_t t = 0; t < T; ++t) tmp[size_t(f) * T + t] = ru.feat.as<float>()[(size_t(t) * W + f) * 2 + 1];
            compare("stft.pha", taps.f32("stft.pha"), tmp.data(), tmp.size());
            if (getenv("RU_TEACHER")) {   // feed the reference features downstream
                const float *rm = taps.f32("stft.mag"), *rp = taps.f32("stft.pha");
                for (uint32_t f = 0; f < RU_F; ++f) for (uint32_t t = 0; t < T; ++t) {
                    ru.feat.as<float>()[(size_t(t) * W + f) * 2] = rm[size_t(f) * T + t];
                    ru.feat.as<float>()[(size_t(t) * W + f) * 2 + 1] = rp[size_t(f) * T + t];
                }
            }
        } else if (name == "enc.conv1") compare_map("enc.conv1", taps.f32("enc.conv1"), ru.map_in_, H, W, W + 2, RU_HALO, 1);
        else if (name == "enc.dense") compare_map("enc.dense", taps.f32("enc.dense"), ru.map_x_[3], H, W, W + 2, RU_HALO, 1);
        else if (name == "enc" || name.rfind("block", 0) == 0 || name == "b0.time") {
            const uint32_t n = T2 * F2 * 64;
            tmp.resize(n);
            if (name == "b0.time") {   // expected = enc + time_mamba(enc); enc [64][T2][F2], b0.time [F2][T2][64]
                const float *e = taps.f32("enc"), *bt = taps.f32("b0.time");
                for (uint32_t t = 0; t < T2; ++t) for (uint32_t f = 0; f < F2; ++f) for (uint32_t c = 0; c < 64; ++c)
                    tmp[(size_t(t) * F2 + f) * 64 + c] = e[(size_t(c) * T2 + t) * F2 + f] + bt[(size_t(f) * T2 + t) * 64 + c];
            } else {
                const float *r = taps.f32(name);
                for (uint32_t t = 0; t < T2; ++t) for (uint32_t f = 0; f < F2; ++f) for (uint32_t c = 0; c < 64; ++c)
                    tmp[(size_t(t) * F2 + f) * 64 + c] = r[(size_t(c) * T2 + t) * F2 + f];
            }
            compare(name.c_str(), tmp.data(), ru.trunk.as<float>(), n);
        } else if (name == "mag.dense") compare_map("mag.dense", taps.f32("mag.dense"), ru.dec_x_[3], T2, F2, F2 + 2, RU_HALO, 1);
        else if (name == "mag.up1") compare_map("mag.up1", taps.f32("mag.up1"), ru.up_, T2, 2 * F2, 2 * F2, 1, 0);
        else if (name == "heads") {
            tmp.resize(size_t(RU_F) * T);
            for (int k = 0; k < 2; ++k) {
                const float *o = (k ? ru.pha : ru.amp).as<float>();
                for (uint32_t f = 0; f < RU_F; ++f) for (uint32_t t = 0; t < T; ++t) tmp[size_t(f) * T + t] = o[size_t(t) * RU_F + f];
                compare(k ? "pha_g" : "amp_g", taps.f32(k ? "pha_g" : "amp_g"), tmp.data(), tmp.size());
            }
        }
    };
    double s = ru.forward(taps.f32("input"), uint32_t(in.shape[0]), out, tap);
    compare("output", taps.f32("output"), out.data(), out.size());
    std::vector<float> o2;
    double plain = 0;
    for (int i = 0; i < 3; ++i) plain += ru.forward(taps.f32("input"), uint32_t(in.shape[0]), o2);
    printf("chunk gpu %.1f ms (with taps %.1f ms)\n", plain / 3 * 1e3, s * 1e3);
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

// RE-USE-laughter on a file: stereo is mixed to mono as 0.70710678 * (L + R); output mono float WAV
static int cmd_restore(const Args &a) {
    auto t0 = std::chrono::steady_clock::now();
    Gpu g(a.metallib);
    ReUse ru(g, a.reuse_weights);
    auto t1 = std::chrono::steady_clock::now();
    Wav w = read_wav(a.pos.at(1));
    if (w.rate != 44100) { fprintf(stderr, "expected 44100 Hz\n"); return 1; }
    const size_t L = w.frames();
    std::vector<float> mono(L), out;
    for (size_t i = 0; i < L; ++i) mono[i] = w.channels == 1 ? w.data[i] : 0.70710678f * (w.data[i * w.channels] + w.data[i * w.channels + 1]);
    if (getenv("MELBAND_PROFILE")) { std::vector<float> tmp; ru.enhance(mono.data(), std::min(L, size_t(ReUse::kChunk)), tmp, a.hop); g.profile = true; }
    if (getenv("RU_NANCHECK")) ru.debug_tap = [&](const std::string &name) {
        auto bad = [](const Buf &b, size_t n, bool half_t) { size_t k = 0; for (size_t i = 0; i < n; ++i) { float v = half_t ? float(b.as<_Float16>()[i]) : b.as<float>()[i]; if (!std::isfinite(v)) ++k; } return k; };
        const size_t nt = size_t(ru.T2) * ru.F2 * 64;
        fprintf(stderr, "  %-10s feat %zu map_in %zu trunk %zu amp %zu pha %zu\n", name.c_str(), bad(ru.feat, ru.feat.size / 4, false),
                bad(ru.map_in_, ru.map_in_.size / 2, true), bad(ru.trunk, nt, false), bad(ru.amp, size_t(ru.frames) * RU_F, false), bad(ru.pha, size_t(ru.frames) * RU_F, false));
    };
    double gpu = ru.enhance(mono.data(), L, out, a.hop);
    if (g.profile) {
        double tot = 0; std::vector<std::pair<double, std::string>> v;
        for (auto &kv : g.prof) { v.push_back({kv.second.second, kv.first}); tot += kv.second.second; }
        std::sort(v.rbegin(), v.rend());
        for (auto &e : v) fprintf(stderr, "  %-18s %5d calls %8.2f ms %5.1f%%\n", e.second.c_str(), g.prof[e.second].first, e.first * 1e3, 100 * e.first / tot);
    }
    Wav o; o.rate = 44100; o.channels = 1; o.data = out;
    write_wav(a.pos.at(2), o);
    auto t2 = std::chrono::steady_clock::now();
    const double amin = L / 44100.0 / 60.0, load = std::chrono::duration<double>(t1 - t0).count(), tot = std::chrono::duration<double>(t2 - t0).count();
    fprintf(stderr, "reuse: %.1f s audio, hop %.2f, load %.2f s, gpu %.3f s, total %.2f s, %.2f s per audio minute (%.2f without load)\n",
            L / 44100.0, a.hop, load, gpu, tot, tot / amin, (tot - load) / amin);
    return 0;
}

// kim (stereo, audio-separator settings) -> mono 0.70710678 * (L + R) -> RE-USE-laughter; one process, weights resident
static int cmd_clean(const Args &a) {
    auto t0 = std::chrono::steady_clock::now();
    Gpu g(a.metallib);
    Kim kim(g, a.weights);
    ReUse ru(g, a.reuse_weights);
    auto t1 = std::chrono::steady_clock::now();
    Wav w = read_wav(a.pos.at(1));
    if (w.rate != 44100) { fprintf(stderr, "expected 44100 Hz\n"); return 1; }
    const size_t L = w.frames();
    std::vector<float> mix(2 * L);
    for (size_t i = 0; i < L; ++i) { mix[i] = w.data[i * w.channels]; mix[L + i] = w.data[i * w.channels + (w.channels > 1 ? 1 : 0)]; }
    float peak = 0;
    for (float v : mix) peak = std::max(peak, std::fabs(v));
    if (peak > 0.9f) for (float &v : mix) v *= 0.9f / peak;
    const size_t C = Kim::kChunk;
    std::vector<size_t> starts;
    for (size_t off = 0; off < L; off += C) { if (off + C >= L) { const size_t tail = L > C ? L - C : 0; if (starts.empty() || starts.back() != tail) starts.push_back(tail); break; } starts.push_back(off); }
    std::vector<double> win(C), res(2 * L, 0.0), cnt(L, 0.0);
    for (size_t i = 0; i < C; ++i) win[i] = 0.54 - 0.46 * std::cos(2.0 * M_PI * double(i) / double(C - 1));
    std::vector<float> part, out;
    for (size_t st : starts) {
        const size_t len = std::min(C, L - st);
        part.resize(2 * len);
        std::memcpy(part.data(), &mix[st], len * 4);
        std::memcpy(part.data() + len, &mix[L + st], len * 4);
        kim.forward(part.data(), uint32_t(len), out);
        const size_t olen = kim.out_len, safe = std::min({len, olen, C});
        for (size_t i = 0; i < safe; ++i) { res[st + i] += out[i] * win[i]; res[L + st + i] += out[olen + i] * win[i]; cnt[st + i] += win[i]; }
    }
    std::vector<float> mono(L);
    float vpeak = 0;
    for (size_t i = 0; i < L; ++i) {
        const double c = std::max(cnt[i], 1e-10);
        const float l = float(res[i] / c), r = float(res[L + i] / c);
        vpeak = std::max({vpeak, std::fabs(l), std::fabs(r)});
        mono[i] = 0.70710678f * (l + r);
    }
    if (vpeak > 0.9f) for (float &v : mono) v *= 0.9f / vpeak;
    auto t2 = std::chrono::steady_clock::now();
    std::vector<float> y;
    ru.enhance(mono.data(), L, y, a.hop);
    Wav o; o.rate = 44100; o.channels = 1; o.data = y;
    write_wav(a.pos.at(2), o);
    auto t3 = std::chrono::steady_clock::now();
    const double amin = L / 44100.0 / 60.0, d = [](auto x, auto y) { return std::chrono::duration<double>(y - x).count(); }(t0, t3);
    fprintf(stderr, "clean: %.1f s audio, load %.2f s, kim %.2f s, reuse %.2f s (hop %.2f), total %.2f s, %.2f s per audio minute\n", L / 44100.0,
            std::chrono::duration<double>(t1 - t0).count(), std::chrono::duration<double>(t2 - t1).count(), std::chrono::duration<double>(t3 - t2).count(), a.hop, d, d / amin);
    return 0;
}

// throughput with N independent GPU queues (one ReUse each) running chunks concurrently from N threads
static int cmd_reuse_conc(const Args &a) {
    const int n = std::stoi(a.pos.at(1)), per = 6;
    Wav w = read_wav(a.pos.at(2));
    std::vector<float> mono(ReUse::kChunk);
    for (size_t i = 0; i < ReUse::kChunk; ++i) mono[i] = w.channels == 1 ? w.data[i] : 0.70710678f * (w.data[i * w.channels] + w.data[i * w.channels + 1]);
    std::vector<std::unique_ptr<Gpu>> gs;
    std::vector<std::unique_ptr<ReUse>> rs;
    for (int i = 0; i < n; ++i) { gs.emplace_back(new Gpu(a.metallib)); rs.emplace_back(new ReUse(*gs.back(), a.reuse_weights)); }
    for (int i = 0; i < n; ++i) { std::vector<float> o; rs[i]->forward(mono.data(), ReUse::kChunk, o); }
    auto t0 = std::chrono::steady_clock::now();
    std::vector<std::thread> th;
    for (int i = 0; i < n; ++i) th.emplace_back([&, i] { NS::AutoreleasePool *pool = NS::AutoreleasePool::alloc()->init(); std::vector<float> o; for (int k = 0; k < per; ++k) rs[i]->forward(mono.data(), ReUse::kChunk, o); pool->release(); });
    for (auto &t : th) t.join();
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("%d queues x %d chunks: %.3f s, %.1f ms per chunk\n", n, per, s, s / (n * per) * 1e3);
    return 0;
}

int main(int argc, char **argv) {
    NS::AutoreleasePool *pool = NS::AutoreleasePool::alloc()->init();
    int rc = 2;
    try {
        Args a = parse(argc, argv);
        if (a.pos.empty()) { fprintf(stderr, "usage: melband separate IN.wav OUT.wav | taps TAPS.safetensors [--weights W] [--metallib M]\n"); }
        else if (a.pos[0] == "taps" && a.pos.size() == 2) rc = cmd_taps(a);
        else if (a.pos[0] == "separate" && a.pos.size() == 3) rc = cmd_separate(a);
        else if (a.pos[0] == "profile" && a.pos.size() == 2) rc = cmd_profile(a);
        else if (a.pos[0] == "reuse-taps" && a.pos.size() == 2) rc = cmd_reuse_taps(a);
        else if (a.pos[0] == "restore" && a.pos.size() == 3) rc = cmd_restore(a);
        else if (a.pos[0] == "clean" && a.pos.size() == 3) rc = cmd_clean(a);
        else if (a.pos[0] == "reuse-conc" && a.pos.size() == 3) rc = cmd_reuse_conc(a);
        else fprintf(stderr, "bad arguments\n");
    } catch (const std::exception &e) {
        fprintf(stderr, "melband: %s\n", e.what());
        rc = 1;
    }
    pool->release();
    return rc;
}
