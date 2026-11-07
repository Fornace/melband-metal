"""End-to-end parity: melband separate on each dev mix window vs audio-separator kim (variants/kim/dev)."""
import json, os, subprocess, sys, glob, numpy as np, soundfile as sf
P = os.path.expanduser('~/works/scratch/pipeline-search'); OUT = os.path.expanduser('~/works/scratch/melband-metal/dev-out')
exe = os.path.expanduser('~/works/repos/melband-metal/build/melband')
snrs = []
for d in sorted(glob.glob(f'{P}/cases/dev/*/')):
    c = os.path.basename(d.rstrip('/'))
    o = f'{OUT}/{c}.wav'
    subprocess.run([exe, 'separate', f'{d}mix.wav', o], check=True, capture_output=True)
    w = json.load(open(f'{d}window.json'))
    y, sr = sf.read(o, dtype='float64', always_2d=True)
    ours = 0.70710678 * y[w['clip_offset']:w['clip_offset'] + w['clip_len']].sum(1)
    ref, _ = sf.read(f'{P}/variants/kim/dev/{c}.wav', dtype='float64')
    n = min(len(ours), len(ref))
    e = ours[:n] - ref[:n]
    snr = 10 * np.log10((ref[:n] ** 2).sum() / max((e ** 2).sum(), 1e-30))
    snrs.append(snr)
    print(f'{c} {snr:6.2f} dB  max|d| {np.abs(e).max():.2e}')
print(f'clips {len(snrs)}  SNR min {min(snrs):.2f}  median {np.median(snrs):.2f}  max {max(snrs):.2f} dB')
