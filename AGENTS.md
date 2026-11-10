# melband-metal

Native C++20 + Metal 4.1 Kim Mel-Band RoFormer vocal separation (`melband`). Read `README.md` first; engineering log,
measurements and rejected experiments: `HANDOFF.md`.

- Build: `make` (Xcode 27, macOS 27+). Parity before any kernel change lands: `build/melband taps TAPS` (output >= 79.9
  dB vs PyTorch fp32) and `tools/parity_dev.py` (>= 60 dB vs audio-separator on the 40 dev clips).
- Benchmarks under `fornace-gpu-lock run`, A/B interleaved, 10-run min/median (`build/melband profile TAPS`).
- Exact-only: a change that lowers parity never becomes the default (owner, 2026-11-07). One dispatch path: a rejected
  variant is deleted, not kept behind an environment variable; git history keeps it.
- `host/` is a squashed git subtree of `Fornace/metal-audio-host`: change those files there, then
  `git subtree pull --prefix=host matchbox::github/Fornace/metal-audio-host main --squash` and run the parity check.

## Homes

| What | Where |
|---|---|
| Code | `~/works/repos/melband-metal`, `matchbox::github/Fornace/melband-metal` |
| Shared host files | `host/`, subtree of `~/works/repos/metal-audio-host` (`matchbox::github/Fornace/metal-audio-host`) |
| Release (binary, metallib, weights, licences, release.json) | R2 `fornace-models/kim-vocals-20261107/`, public `https://pub-06296f388be24ad49bd4b3555598523b.r2.dev/kim-vocals-20261107/` |
| Local install | `~/Models/kim-vocals-current` via `~/works/repos/fornace-models/install.sh kim-vocals` |
| Release staging copy | `~/works/artifacts/fornace-audio-releases/kim-vocals-20261107` |
| Source checkpoint | UVR public `vocals_mel_band_roformer.ckpt`, SHA-256 87201f4d…7559e (audio-separator 0.48.0) |
| Team skill | `fornace-speech` (`soffio://skills/team/fornace/fornace-speech`), covering the four family tools |
| Restoration companion | `~/works/repos/reuse-metal` |
