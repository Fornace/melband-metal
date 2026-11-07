#include "kim.h"
#include "safetensors.h"
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <dispatch/dispatch.h>

namespace {
uint16_t f2h(float f) { _Float16 x = (_Float16)f; uint16_t h; std::memcpy(&h, &x, 2); return h; }
uint32_t cdiv(uint32_t a, uint32_t b) { return (a + b - 1) / b; }

// W [N][K] fp32 (PyTorch Linear) -> dst [K][N] fp16, 64x64 tiles for cache locality
void put_t_half(uint16_t *dst, const float *W, size_t N, size_t K) {
    for (size_t n0 = 0; n0 < N; n0 += 64)
        for (size_t k0 = 0; k0 < K; k0 += 64)
            for (size_t n = n0; n < std::min(N, n0 + 64); ++n)
                for (size_t k = k0; k < std::min(K, k0 + 64); ++k) dst[k * N + n] = f2h(W[n * K + k]);
}
void put_scaled(float *dst, const float *src, size_t n, float s) { for (size_t i = 0; i < n; ++i) dst[i] = src[i] * s; }
}  // namespace

Kim::Kim(Gpu &g, const std::string &path) : g_(g) {
    SafeTensors w(path);
    const float sq = std::sqrt(float(MB_DIM));

    // STFT tables (double precision, rounded once)
    win_ = g.alloc(MB_NFFT * 4);
    tw_ = g.alloc(1024 * 8);
    for (int k = 0; k < MB_NFFT; ++k) win_.as<float>()[k] = float(0.5 - 0.5 * std::cos(2.0 * M_PI * k / MB_NFFT));
    for (int m = 0; m < 1024; ++m) {
        tw_.as<float>()[2 * m] = float(std::cos(-2.0 * M_PI * m / MB_NFFT));
        tw_.as<float>()[2 * m + 1] = float(std::sin(-2.0 * M_PI * m / MB_NFFT));
    }

    // bands
    const int32_t *nfb = w.i32("meta.num_freqs_per_band", MB_BANDS);
    const StTensor &fi_t = w.get("meta.freq_indices");
    const int32_t *fi = static_cast<const int32_t *>(fi_t.data);
    const uint32_t nfreq_total = uint32_t(fi_t.numel() / 2);
    band_nf.resize(MB_BANDS);
    band_off.resize(MB_BANDS);
    band_freqs_ = g.alloc(nfreq_total * 4);
    band_info_ = g.alloc(MB_BANDS * 8);
    for (uint32_t i = 0; i < nfreq_total; ++i) band_freqs_.as<uint32_t>()[i] = uint32_t(fi[2 * i] / 2);
    uint32_t fofs = 0;
    for (int b = 0; b < MB_BANDS; ++b) {
        band_nf[b] = uint32_t(nfb[b]);
        band_off[b] = 4 * fofs;
        band_info_.as<uint32_t>()[2 * b] = fofs;
        band_info_.as<uint32_t>()[2 * b + 1] = band_nf[b];
        fofs += band_nf[b];
    }
    if (fofs != nfreq_total) throw std::runtime_error("band table mismatch");
    total_in = 4 * fofs;
    band_g_ = g.alloc(total_in * 4);
    band_wt_ = g.alloc(size_t(total_in) * MB_DIM * 4);
    band_b_ = g.alloc(MB_BANDS * MB_DIM * 4);
    for (int b = 0; b < MB_BANDS; ++b) {
        const uint32_t din = 4 * band_nf[b], off = band_off[b];
        const std::string pre = "band_split.to_features." + std::to_string(b);
        put_scaled(band_g_.as<float>() + off, w.f32(pre + ".0.gamma", din), din, std::sqrt(float(din)));
        const float *W = w.f32(pre + ".1.weight", int64_t(MB_DIM) * din);
        float *wt = band_wt_.as<float>() + size_t(off) * MB_DIM;
        for (uint32_t c = 0; c < MB_DIM; ++c)
            for (uint32_t j = 0; j < din; ++j) wt[size_t(j) * MB_DIM + c] = W[size_t(c) * din + j];
        std::memcpy(band_b_.as<float>() + b * MB_DIM, w.f32(pre + ".1.bias", MB_DIM), MB_DIM * 4);
    }

    // transformers: index L = 2 * block + (0 time, 1 freq)
    for (int L = 0; L < 12; ++L) {
        const std::string pre = "layers." + std::to_string(L / 2) + "." + std::to_string(L % 2) + ".";
        Layer &ly = layers_[L];
        ly.g_attn = g.alloc(MB_DIM * 4);
        put_scaled(ly.g_attn.as<float>(), w.f32(pre + "layers.0.0.norm.gamma", MB_DIM), MB_DIM, sq);
        ly.wqkv = g.alloc(size_t(MB_DIM) * kQkvLd * 2);   // [384][1544]: q k v (1536) then the 8 head-gate logits
        {
            std::vector<uint16_t> t(size_t(MB_DIM) * 3 * MB_INNER);
            put_t_half(t.data(), w.f32(pre + "layers.0.0.to_qkv.weight", 3 * MB_INNER * MB_DIM), 3 * MB_INNER, MB_DIM);
            const float *wgt = w.f32(pre + "layers.0.0.to_gates.weight", MB_HEADS * MB_DIM);
            for (uint32_t k = 0; k < MB_DIM; ++k) {
                std::memcpy(ly.wqkv.as<uint16_t>() + size_t(k) * kQkvLd, t.data() + size_t(k) * 3 * MB_INNER, 3 * MB_INNER * 2);
                for (uint32_t h = 0; h < MB_HEADS; ++h) ly.wqkv.as<uint16_t>()[size_t(k) * kQkvLd + 3 * MB_INNER + h] = f2h(wgt[h * MB_DIM + k]);
            }
        }
        ly.wg = g.alloc(MB_HEADS * MB_DIM * 4);
        std::memcpy(ly.wg.ptr(), w.f32(pre + "layers.0.0.to_gates.weight", MB_HEADS * MB_DIM), MB_HEADS * MB_DIM * 4);
        ly.bg = g.alloc(MB_HEADS * 4);
        std::memcpy(ly.bg.ptr(), w.f32(pre + "layers.0.0.to_gates.bias", MB_HEADS), MB_HEADS * 4);
        ly.wout = g.alloc(size_t(MB_INNER) * MB_DIM * 2);
        put_t_half(ly.wout.as<uint16_t>(), w.f32(pre + "layers.0.0.to_out.0.weight", MB_DIM * MB_INNER), MB_DIM, MB_INNER);
        ly.g_ff = g.alloc(MB_DIM * 4);
        put_scaled(ly.g_ff.as<float>(), w.f32(pre + "layers.0.1.net.0.gamma", MB_DIM), MB_DIM, sq);
        ly.w1 = g.alloc(size_t(MB_DIM) * MB_FF * 2);
        put_t_half(ly.w1.as<uint16_t>(), w.f32(pre + "layers.0.1.net.1.weight", MB_FF * MB_DIM), MB_FF, MB_DIM);
        ly.b1 = g.alloc(MB_FF * 4);
        std::memcpy(ly.b1.ptr(), w.f32(pre + "layers.0.1.net.1.bias", MB_FF), MB_FF * 4);
        ly.w2 = g.alloc(size_t(MB_FF) * MB_DIM * 2);
        put_t_half(ly.w2.as<uint16_t>(), w.f32(pre + "layers.0.1.net.4.weight", MB_DIM * MB_FF), MB_DIM, MB_FF);
        ly.b2 = g.alloc(MB_DIM * 4);
        std::memcpy(ly.b2.ptr(), w.f32(pre + "layers.0.1.net.4.bias", MB_DIM), MB_DIM * 4);
        ly.g_out = g.alloc(MB_DIM * 4);
        put_scaled(ly.g_out.as<float>(), w.f32(pre + "norm.gamma", MB_DIM), MB_DIM, sq);
    }

    // rotary tables: angle = float(pos) * freq (fp32 product as in torch), cos/sin rounded once
    const float *rf = w.f32("meta.rotary_freqs", 32);
    auto rope = [&](uint32_t npos) {
        Buf b = g.alloc(size_t(npos) * 32 * 8);
        for (uint32_t pos = 0; pos < npos; ++pos)
            for (int i = 0; i < 32; ++i) {
                const float ang = float(pos) * rf[i];
                b.as<float>()[(pos * 32 + i) * 2] = float(std::cos(double(ang)));
                b.as<float>()[(pos * 32 + i) * 2 + 1] = float(std::sin(double(ang)));
            }
        return b;
    };
    rope_time_ = rope(kMaxFrames);
    rope_freq_ = rope(MB_BANDS);

    // mask estimator
    m_w1_ = g.alloc(size_t(MB_BANDS) * MB_DIM * MB_FF * 2);
    m_b1_ = g.alloc(size_t(MB_BANDS) * MB_FF * 4);
    m_w2_ = g.alloc(size_t(MB_BANDS) * MB_FF * MB_FF * 2);
    m_b2_ = g.alloc(size_t(MB_BANDS) * MB_FF * 4);
    m_w3_ = g.alloc(size_t(MB_FF) * 2 * total_in * 2);
    m_b3_ = g.alloc(size_t(2) * total_in * 4);
    for (int b = 0; b < MB_BANDS; ++b) m3_maxN_ = std::max(m3_maxN_, 8 * band_nf[b]);
    const SafeTensors *wp = &w;   // blocks copy captured C++ objects; the copy's destructor would unmap
    dispatch_apply(MB_BANDS, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t bi) {
        const int b = int(bi);
        const SafeTensors &w = *wp;
        const std::string pre = "mask_estimators.0.to_freqs." + std::to_string(b) + ".0.";
        const uint32_t n3 = 8 * band_nf[b];
        put_t_half(m_w1_.as<uint16_t>() + size_t(b) * MB_DIM * MB_FF, w.f32(pre + "0.weight", MB_FF * MB_DIM), MB_FF, MB_DIM);
        std::memcpy(m_b1_.as<float>() + b * MB_FF, w.f32(pre + "0.bias", MB_FF), MB_FF * 4);
        put_t_half(m_w2_.as<uint16_t>() + size_t(b) * MB_FF * MB_FF, w.f32(pre + "2.weight", MB_FF * MB_FF), MB_FF, MB_FF);
        std::memcpy(m_b2_.as<float>() + b * MB_FF, w.f32(pre + "2.bias", MB_FF), MB_FF * 4);
        put_t_half(m_w3_.as<uint16_t>() + size_t(MB_FF) * 2 * band_off[b], w.f32(pre + "4.weight", int64_t(n3) * MB_FF), n3, MB_FF);
        std::memcpy(m_b3_.as<float>() + 2 * band_off[b], w.f32(pre + "4.bias", n3), n3 * 4);
    });
    // per-frequency mask sources (at most 2 bands per frequency)
    ftab_ = g.alloc(MB_FREQS * 2 * 8);
    int32_t *ft = ftab_.as<int32_t>();
    for (int i = 0; i < MB_FREQS * 4; ++i) ft[i] = (i % 2 == 0) ? -1 : 0;
    std::vector<int> used(MB_FREQS, 0);
    for (int b = 0; b < MB_BANDS; ++b)
        for (uint32_t k = 0; k < band_nf[b]; ++k) {
            const uint32_t f = band_freqs_.as<uint32_t>()[band_info_.as<uint32_t>()[2 * b] + k];
            if (used[f] >= 2) throw std::runtime_error("more than 2 bands on a frequency");
            ft[(f * 2 + used[f]) * 2] = int32_t(2 * band_off[b] + 4 * k);
            ft[(f * 2 + used[f]) * 2 + 1] = int32_t(4 * band_nf[b]);
            ++used[f];
        }
    const int32_t *nbf = w.i32("meta.num_bands_per_freq", MB_FREQS);
    for (int f = 0; f < MB_FREQS; ++f) if (used[f] != nbf[f]) throw std::runtime_error("bands-per-frequency mismatch");

    // GEMM group tables
    auto groups = [&](std::vector<GroupEntry> v) { Buf b = g.alloc(v.size() * sizeof(GroupEntry)); std::memcpy(b.ptr(), v.data(), v.size() * sizeof(GroupEntry)); return b; };
    grp_n1536_ = groups({{0, 0, 0, 0, MB_FF, MB_FF, MB_FF, 0}});
    grp_qkv_ = groups({{0, 0, 0, 0, kQkvLd, kQkvLd, kQkvLd, 0}});
    grp_n384_ = groups({{0, 0, 0, 0, MB_DIM, MB_DIM, MB_DIM, 0}});
    std::vector<GroupEntry> m1, m2, m3;
    for (uint32_t b = 0; b < MB_BANDS; ++b) {
        const uint32_t hb = b * kMaxFrames * MB_FF;
        m1.push_back({b * MB_DIM, b * MB_DIM * MB_FF, hb, b * MB_FF, MB_FF, MB_FF, MB_FF, 0});
        m2.push_back({hb, b * MB_FF * MB_FF, hb, b * MB_FF, MB_FF, MB_FF, MB_FF, 0});
        const uint32_t n3 = 8 * band_nf[b];
        m3.push_back({hb, MB_FF * 2 * band_off[b], 2 * band_off[b], 2 * band_off[b], n3, n3, 2 * total_in, 0});
    }
    grp_m1_ = groups(m1);
    grp_m2_ = groups(m2);
    grp_m3_ = groups(m3);

    // activations, sized for a full chunk
    const size_t rows = size_t(kMaxFrames) * MB_BANDS;
    audio_in_ = g.alloc(size_t(2) * kChunk * 4);
    audio_out = g.alloc(size_t(2) * kChunk * 4);
    spec = g.alloc(size_t(2) * MB_FREQS * kMaxFrames * 8);
    y_ = g.alloc(size_t(2) * MB_FREQS * kMaxFrames * 8);
    frames_buf_ = g.alloc(size_t(2) * kMaxFrames * MB_NFFT * 4);
    x = g.alloc(rows * MB_DIM * 4);
    xn_ = g.alloc(rows * MB_DIM * 2);
    qkv_ = g.alloc(rows * kQkvLd * 2);
    gate_ = g.alloc(rows * MB_HEADS * 4);
    ao_ = g.alloc(rows * MB_INNER * 2);
    h_ = g.alloc(rows * MB_FF * 2);
    dlt_ = g.alloc(rows * MB_DIM * 2);
    xh_ = g.alloc(rows * MB_DIM * 2);
    h1_ = g.alloc(size_t(MB_BANDS) * kMaxFrames * MB_FF * 2);
    h2_ = g.alloc(size_t(MB_BANDS) * kMaxFrames * MB_FF * 2);
    pglu = g.alloc(size_t(kMaxFrames) * 2 * total_in * 4);
}

double Kim::forward(const float *in, uint32_t len, std::vector<float> &out, const std::function<void(const std::string &)> &tap) {
    if (len > kChunk || len <= MB_NFFT / 2) throw std::runtime_error("chunk length out of range");
    frames = 1 + len / MB_HOP;
    out_len = MB_HOP * (frames - 1);
    const uint32_t rows = frames * MB_BANDS;
    std::memcpy(audio_in_.ptr(), in, size_t(2) * len * 4);
    double gpu_s = 0;
    auto stage = [&](const char *name) {
        if (!tap) { g_.barrier(); return; }
        gpu_s += g_.end_wait();
        tap(name);
        g_.begin();
    };
    const MTL::Size t128(128, 1, 1);
    g_.begin();
    g_.dispatch("stft_fwd", {audio_in_, win_, tw_, spec}, StftP{len, frames}, MTL::Size(frames, 2, 1), MTL::Size(1024, 1, 1));
    stage("stft");
    g_.dispatch("band_split", {spec, band_freqs_, band_info_, band_g_, band_wt_, band_b_, x}, BandP{frames, total_in},
                MTL::Size(cdiv(frames, 8), MB_BANDS, 1), MTL::Size(384, 1, 1));
    stage("band_split");
    const NormP np{rows, 1e-12f};
    const MTL::Size nrm(cdiv(rows, 4), 1, 1);
    const float scale_log2 = 0.125f * 1.4426950408889634f;
    for (int L = 0; L < 12; ++L) {
        const Layer &ly = layers_[L];
        const bool time = (L % 2) == 0;
        static const bool nochain = getenv("KIM_NO_CHAIN") != nullptr;
        if (L == 0 || nochain) { g_.dispatch("rmsnorm_h", {x, ly.g_attn, xn_}, np, nrm, t128); g_.barrier(); }
        g_.dispatch("gemm_half_ls", {xn_, ly.wqkv, qkv_, ly.b1, grp_qkv_}, GemmP{rows, MB_DIM, kQkvLd, MB_DIM, kQkvLd, kQkvLd, 0, 0, 0, 0},
                    MTL::Size(cdiv(kQkvLd, 128), cdiv(rows, 64), 1), t128);
        g_.barrier();
        const AttnP ap = time ? AttnP{frames, MB_BANDS, 1, MB_BANDS, scale_log2} : AttnP{MB_BANDS, 1, MB_BANDS, frames, scale_log2};
        static const bool w8 = getenv("KIM_ATT_W8") != nullptr;
        if (time && w8) g_.dispatch("attention_w8", {qkv_, ly.bg, rope_time_, ao_}, ap, MTL::Size(cdiv(ap.seq_len, 128), MB_HEADS, ap.num_seq), MTL::Size(256, 1, 1));
        else g_.dispatch(time ? "attention" : "attention_freq", {qkv_, ly.bg, time ? rope_time_ : rope_freq_, ao_}, ap,
                         MTL::Size(cdiv(ap.seq_len, 64), MB_HEADS, ap.num_seq), t128);
        g_.barrier();
        static const bool old_resid = getenv("KIM_FUSED_RESID") == nullptr;   // fused fp16 increments cost 0.3 dB: opt-in only
        if (old_resid) {
            g_.dispatch("gemm_resid_ls", {ao_, ly.wout, x, ly.b2, grp_n384_}, GemmP{rows, MB_INNER, MB_DIM, MB_INNER, MB_DIM, MB_DIM, 0, 0, 0, 0},
                        MTL::Size(MB_DIM / 128, cdiv(rows, 64), 1), t128);
            g_.barrier();
            g_.dispatch("rmsnorm_h", {x, ly.g_ff, xn_}, np, nrm, t128);
        } else {   // out-proj writes an fp16 increment; the FF norm adds it to x
            g_.dispatch("gemm_half_ls", {ao_, ly.wout, dlt_, ly.b2, grp_n384_}, GemmP{rows, MB_INNER, MB_DIM, MB_INNER, MB_DIM, MB_DIM, 0, 0, 0, 0},
                        MTL::Size(MB_DIM / 128, cdiv(rows, 64), 1), t128);
            g_.barrier();
            g_.dispatch("rmsnorm_add_h", {x, dlt_, ly.g_ff, ly.g_ff, xn_}, np, nrm, t128);
        }
        g_.barrier();
        g_.dispatch(getenv("KIM_OLD_H") ? "gemm_gelu" : "gemm_gelu_bl", {xn_, ly.w1, h_, ly.b1, grp_n1536_}, GemmP{rows, MB_DIM, MB_FF, MB_DIM, MB_FF, MB_FF, 0, 0, 0, 0},
                    MTL::Size(MB_FF / 128, cdiv(rows, 64), 1), t128);
        g_.barrier();
        if (old_resid) {
            g_.dispatch("gemm_resid_bias_ls", {h_, ly.w2, x, ly.b2, grp_n384_}, GemmP{rows, MB_FF, MB_DIM, MB_FF, MB_DIM, MB_DIM, 0, 0, 0, 0},
                        MTL::Size(MB_DIM / 128, cdiv(rows, 64), 1), t128);
            g_.barrier();
            if (L < 11) g_.dispatch("rmsnorm_chain", {x, ly.g_out, layers_[L + 1].g_attn, xn_}, np, nrm, t128);
            else g_.dispatch("rmsnorm_fh", {x, ly.g_out, xh_}, np, nrm, t128);
        } else {   // FF2 (+ bias) writes an fp16 increment; the output norm adds it
            g_.dispatch("gemm_bias_h", {h_, ly.w2, dlt_, ly.b2, grp_n384_}, GemmP{rows, MB_FF, MB_DIM, MB_FF, MB_DIM, MB_DIM, 0, 0, 0, 0},
                        MTL::Size(MB_DIM / 128, cdiv(rows, 64), 1), t128);
            g_.barrier();
            if (L < 11) g_.dispatch("rmsnorm_add_chain", {x, dlt_, ly.g_out, layers_[L + 1].g_attn, xn_}, np, nrm, t128);
            else g_.dispatch("rmsnorm_add_fh", {x, dlt_, ly.g_out, ly.g_out, xh_}, np, nrm, t128);
        }
        stage((std::string("layer") + std::to_string(L / 2) + (time ? ".time" : ".freq")).c_str());
    }
    g_.dispatch(getenv("KIM_OLD_H") ? "gemm_tanh" : (getenv("KIM_NO_BL") ? "gemm_tanh_ls" : "gemm_tanh_bl"), {xh_, m_w1_, h1_, m_b1_, grp_m1_}, GemmP{frames, MB_DIM, MB_FF, MB_BANDS * MB_DIM, 0, 0, 0, 0, 0, 0},
                MTL::Size(MB_FF / 128, cdiv(frames, 64), MB_BANDS), t128);
    g_.barrier();
    g_.dispatch(getenv("KIM_OLD_H") ? "gemm_tanh" : (getenv("KIM_NO_BL") ? "gemm_tanh_ls" : "gemm_tanh_bl"), {h1_, m_w2_, h2_, m_b2_, grp_m2_}, GemmP{frames, MB_FF, MB_FF, MB_FF, 0, 0, 0, 0, 0, 0},
                MTL::Size(MB_FF / 128, cdiv(frames, 64), MB_BANDS), t128);
    g_.barrier();
    g_.dispatch("gemm_f32_bias", {h2_, m_w3_, pglu, m_b3_, grp_m3_}, GemmP{frames, MB_FF, 0, MB_FF, 0, 0, 0, 0, 0, 0},
                MTL::Size(cdiv(m3_maxN_, 128), cdiv(frames, 64), MB_BANDS), t128);
    stage("mask");
    g_.dispatch("mask_apply", {pglu, spec, ftab_, y_}, MaskP{frames, 2 * total_in}, MTL::Size(cdiv(frames, 64), MB_FREQS, 2), MTL::Size(64, 1, 1));
    g_.barrier();
    g_.dispatch("istft_frames", {y_, win_, tw_, frames_buf_}, IstftP{frames, out_len}, MTL::Size(frames, 2, 1), MTL::Size(1024, 1, 1));
    g_.barrier();
    g_.dispatch("istft_ola", {frames_buf_, win_, audio_out}, IstftP{frames, out_len}, MTL::Size(cdiv(out_len, 256), 2, 1), MTL::Size(256, 1, 1));
    gpu_s += g_.end_wait();
    out.assign(audio_out.as<float>(), audio_out.as<float>() + size_t(2) * out_len);
    // istft_ola writes [2][out_len] contiguously
    return gpu_s;
}
