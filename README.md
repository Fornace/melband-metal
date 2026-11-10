# melband-metal

**Vocal separation on Apple Silicon, native C++20 + Metal 4.1.** `melband` runs the Kim Mel-Band RoFormer vocals
model, the separator Fornace chose by blind listening for its Italian dialogue corpus, as one binary with no
Python.

- **10 minutes of stereo audio to vocals in 6.4 s** on an M5 Max (0.64 s per audio minute), 26x faster than the same
  model in python-audio-separator (PyTorch on MPS, 17 s per audio minute).
- **Same output as the reference model:** 80 dB SNR against the PyTorch fp32 model on a full 11 s chunk, 60-73 dB
  against python-audio-separator's files on 40 test clips. Same chunking and normalisation as audio-separator.
- **Simple to deploy:** one binary, one metallib, one weights file. Reads any WAV, writes 32-bit float WAV.

Use it for isolated vocals or dialogue from a mix: dubbing and corpus cleaning, karaoke stems, removing music and
effects before ASR, TTS or voice cloning. For clean speech after separation, chain it with
[reuse-metal](https://github.com/Fornace/reuse-metal).

## Install

On a Fornace Mac, through the model registry (binary, metallib and weights, BLAKE3-verified):

```bash
cd ~/works/repos/fornace-models && ./install.sh kim-vocals
~/Models/kim-vocals-current/bin/melband separate mix.wav vocals.wav
```

From source (macOS 27+, Xcode 27, Apple Silicon):

```bash
make
mkdir -p models && curl -L -o models/weights.safetensors \
  https://pub-06296f388be24ad49bd4b3555598523b.r2.dev/kim-vocals-20261107/models/weights.safetensors
build/melband separate mix.wav vocals.wav --weights models/weights.safetensors
```

## Use

```bash
melband separate IN.wav OUT.wav [--weights W] [--metallib M]
```

- **Input:** WAV at 44.1 kHz, mono or stereo, PCM 16/24/32-bit or float. Convert anything else first:
  `ffmpeg -i in.mp4 -ac 2 -ar 44100 -c:a pcm_f32le mix.wav`.
- **Output:** stereo float WAV of the vocals, peak-limited to 0.9 like audio-separator. The instrumental is the mix
  minus the vocals.
- **Weights lookup:** `--weights`, then `$MELBAND_WEIGHTS`, then `../models/weights.safetensors` next to the binary,
  then `~/Models/kim-vocals-current/models/weights.safetensors`.
- The progress line reports audio length, chunks, load time, GPU time and seconds per audio minute.

## How it works

Every stage is a Metal 4.1 kernel on an `MTL4CommandQueue`: STFT (radix-2 FFT), band split, six blocks of time and
frequency RoFormer transformers (gated attention with rotary embeddings as a flash-attention kernel on `matmul2d`
tensor ops, GELU feed-forward), the per-band mask estimator and the inverse STFT. GEMMs use `matmul2d` cooperative
tensors with fused epilogues (bias, GELU, tanh, residual add) stored through the library's coalesced layout.
Activations are fp16 with fp32 accumulation, residual stream and normalisation.

Chunking follows audio-separator's MDXC path for this model: 485,100-sample chunks (`dim_t` 1101), step equal to the
chunk, the tail chunk aligned to the end with Hamming-weighted averaging, input and output peak-normalised to 0.9.

## Verify and profile

```bash
~/path/to/audio-separator-venv/bin/python tools/export_reference.py CKPT YAML OUTDIR taps.safetensors mix.wav
build/melband taps taps.safetensors      # SNR per stage: STFT, band split, 12 transformers, mask, output
build/melband profile taps.safetensors   # GPU time per kernel on one chunk
python3 tools/parity_dev.py              # end to end vs audio-separator outputs (paths inside)
```

## Files

| Path | What |
|---|---|
| `kernels/melband.metal` | all kernels (MSL 4.1) |
| `src/kim.cpp` | weight preparation and the per-chunk dispatch sequence |
| `src/main.cpp` | CLI: chunking, normalisation, WAV I/O |
| `host/` | shared host files, git subtree of `Fornace/metal-audio-host`: Metal 4 runtime (MTL4 queue, residency set, argument table, parameter ring), mmap safetensors, WAV I/O |
| `tools/` | reference export, parity and GEMM probes |
| `third_party/metal-cpp` | Apple metal-cpp (macOS 27.0.1), Apache-2.0 |

Weights: [`kim-vocals-20261107`](https://pub-06296f388be24ad49bd4b3555598523b.r2.dev/kim-vocals-20261107/release.json)
on Cloudflare R2 (model MIT, Kimberley Jensen; digests in `release.json`).

## The family

Four native Metal 4.1 speech tools, installed the same way and covered by one team skill, `fornace-speech`.

| Tool | Does | Repo | Install |
|---|---|---|---|
| kim-vocals (`melband`) | vocals and dialogue out of a mix | [melband-metal](https://github.com/Fornace/melband-metal) | `./install.sh kim-vocals` |
| reuse-laughter (`reuse`) | speech restoration that keeps laughs and breaths | [reuse-metal](https://github.com/Fornace/reuse-metal) | `./install.sh reuse-laughter` |
| orukeet | transcription with word times, SRT and VTT, diarization, VAD | [orukeet-metal](https://github.com/Fornace/orukeet-metal) | `./install.sh orukeet` |
| ears (`ears`) | voice quality, emotion, vocal bursts, speaker vectors | [ears-metal](https://github.com/Fornace/ears-metal) | `./install.sh ears` |
