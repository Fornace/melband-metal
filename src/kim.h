// Kim Mel-Band RoFormer vocals model on Metal 4: weights resident, one 485100-sample chunk per forward().
#pragma once
#include "gpu.h"
#include "params.h"
#include <functional>
#include <string>
#include <vector>

class Kim {
public:
    static constexpr uint32_t kChunk = MB_HOP * 1100;          // 485100 samples (inference.dim_t 1101)
    static constexpr uint32_t kMaxFrames = 1101;
    static constexpr uint32_t kQkvLd = 3 * MB_INNER + MB_HEADS;  // qkv row: q k v then 8 gate logits
    Kim(Gpu &g, const std::string &weights_path);
    // in: planar stereo [2][len], len <= kChunk; out: planar stereo [2][hop * (frames - 1)]
    // tap(name) runs after each stage with the GPU idle, for parity checks; nullptr in production.
    double forward(const float *in, uint32_t len, std::vector<float> &out, const std::function<void(const std::string &)> &tap = nullptr);

    // device buffers readable at tap points
    Buf spec, x, pglu, audio_out;
    uint32_t frames = 0, out_len = 0;
    uint32_t total_in = 0;                                      // 7916
    std::vector<uint32_t> band_nf, band_off;                    // freqs per band, column offset of band (4 * freqs before it)

private:
    struct Layer {
        Buf g_attn, wqkv, wg, bg, wout, g_ff, w1, b1, w2, b2, g_out;
    };
    Gpu &g_;
    Buf win_, tw_, audio_in_, frames_buf_, y_;
    Buf band_freqs_, band_info_, band_g_, band_wt_, band_b_;
    Layer layers_[12];
    Buf rope_time_, rope_freq_;
    Buf xn_, qkv_, gate_, ao_, h_, dlt_, xh_, h1_, h2_;
    Buf m_w1_, m_b1_, m_w2_, m_b2_, m_w3_, m_b3_, ftab_;
    Buf grp_n1536_, grp_qkv_, grp_n384_, grp_m1_, grp_m2_, grp_m3_;
    uint32_t m3_maxN_ = 0;
};
