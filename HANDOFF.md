# melband-metal handoff

Goal (Francesco, 2026-11-07): native C++20 + Metal 4.1 port of the Kim Mel-Band RoFormer vocal separator
(the separator he picked by blind listening, `~/works/artifacts/realtime-ming/pipeline-search/decisions.md`),
end to end at least 2x faster than the htdemucs MLX port (`demucs-mlx-swift`) on the same audio.

## Contract

- Reference: audio-separator 0.48.0 MDXC path in `~/works/scratch/pipeline-search/.venv`, model code
  `audio_separator/separator/uvr_lib_v5/roformer/mel_band_roformer.py`, fp32, `use_autocast=False`.
- Chunking as audio-separator runs kim: chunk = stft_hop 441 * (inference.dim_t 1101 - 1) = 485100 samples, overlap 1
  (step = chunk), Hamming-weighted average only where the tail chunk (start = len - chunk) overlaps. Input peak
  normalised to 0.9 when above it; output the same.
- Parity target: our vocals vs the PyTorch fp32 model on the same chunk, SNR reported per tap; end to end vs the
  audio-separator files in `~/works/scratch/pipeline-search/variants/kim/dev/*.wav` (40 dev clips).
- Speed target: wall time of the CLI on the same long stereo 44.1 kHz file, both tools process-cold and warm,
  >= 2x faster than `demucs-mlx-swift separate --model htdemucs --two-stems vocals`.

## Model facts (from the yaml and code)

dim 384, depth 6 blocks of (time transformer, freq transformer), each transformer = 1 x (gated attention with
rotary on full head dim 64, 8 heads; FF 384->1536 GELU ->384) + output RMSNorm. RMSNorm = x/max(|x|,1e-12)*sqrt(d)*g.
60 mel bands (librosa mel, [0][0] and [-1][-1] forced 1), freq index order f*2+s (stereo interleaved), band input =
for each freq in band, for s in 0,1: (re, im). Mask estimator per band: Linear 384->1536 tanh, 1536->1536 tanh,
1536->2*dim_in, GLU. Masks averaged over bands per freq, complex-multiplied with the STFT, iSTFT (hann 2048, hop 441,
center, reflect pad).

## Homes

| What | Where |
|---|---|
| Code | `~/works/repos/melband-metal` |
| Weights (converted) | `~/Models/kim-melband-vocals/` |
| metal-cpp (read-only) | `~/works/reference/metal-cpp-macOS27.0.1` |
| Scratch (bench input, taps) | `~/works/scratch/melband-metal/` |

## Status

See the log at the end of this file; update it at each milestone.

## Log

- 2026-11-07 v0 (exact fp16 path): all stages run on MTL4 with matmul2d GEMMs (64x128, 4 SG, fused epilogues) and a
  rotary-fused flash attention. Parity on one 11 s chunk vs PyTorch fp32 CPU: output SNR 79.9 dB (max |d| 1.6e-5),
  STFT 135 dB, transformer taps 59-69 dB. 10 min stereo (`bench10.wav`, Il Post): 7.7 s end to end (0.77 s per
  audio minute, load 0.5 s), vs audio-separator kim 17 s/min and demucs-mlx-swift htdemucs 4.2 s (0.42 s/min) on the
  same file. GEMM probe: fp16 matmul2d 47-55 TFLOP/s on kim shapes (64x128 tiles). Kim is ~25 TFLOP per audio minute.
- 2026-11-07 parity on the voted outputs: `tools/parity_dev.py`, 40 dev windows vs audio-separator kim
  (`variants/kim/dev`, MPS fp32): SNR min 60.6, median 66.9, max 72.6 dB, max |d| ~1e-4.
- 2026-11-07 profile (`melband profile TAPS`), one full chunk 124 ms: attention 28 ms, GEMMs 82 ms (QKV 21, FF1 24,
  FF2 24, out 13), RMSNorm 18 ms, gates 3.6 ms, STFT/iSTFT/band/mask < 4 ms.
- Target analysis: htdemucs (demucs-mlx-swift) is 0.42 s per audio minute on long audio (the earlier 5 s/min was
  startup over short clips). 2x faster = 0.21 s/min = ~38 ms per kim chunk, below the int8 GEMM floor alone
  (3.6 TOP at the measured 68-102 TOP/s int8 matmul2d). fp16 matmul2d measured 47-55 TFLOP/s, relaxed precision no
  faster. Estimated ceilings: exact fp16 with fused norms / coalesced epilogues / better attention ~0.6 s/min;
  W8A8 int8 (needs a listening check) ~0.45-0.5 s/min. Not started: those optimisations, RE-USE port.
