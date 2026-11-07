"""Export Kim Mel-Band RoFormer weights and band tables, and dump PyTorch fp32 reference taps for one chunk.

Run with the audio-separator venv (it owns the reference model code):
  ~/works/scratch/pipeline-search/.venv/bin/python -I tools/export_reference.py CKPT YAML MODEL_DIR TAPS.safetensors MIX.wav
"""
import sys, yaml, json, numpy as np, torch, soundfile as sf
from safetensors.torch import save_file
from audio_separator.separator.uvr_lib_v5.roformer.mel_band_roformer import MelBandRoformer

ckpt, cfg_path, model_dir, taps_path, mix_path = sys.argv[1:6]
cfg = yaml.load(open(cfg_path), Loader=yaml.FullLoader)
m = cfg['model']
keep = ['dim', 'depth', 'stereo', 'num_stems', 'time_transformer_depth', 'freq_transformer_depth', 'num_bands', 'dim_head',
        'heads', 'attn_dropout', 'ff_dropout', 'flash_attn', 'dim_freqs_in', 'sample_rate', 'stft_n_fft', 'stft_hop_length',
        'stft_win_length', 'stft_normalized', 'mask_estimator_depth']
model = MelBandRoformer(**{k: m[k] for k in keep})
sd = torch.load(ckpt, map_location='cpu', weights_only=False)
if isinstance(sd, dict) and 'state_dict' in sd: sd = sd['state_dict']
missing, unexpected = model.load_state_dict(sd, strict=False)
print('missing', missing, 'unexpected', unexpected)
assert not missing and not unexpected
model.eval()

# weights (fp32, original names) + band tables
w = {k: v.detach().float().clone().contiguous() for k, v in model.state_dict().items()
     if not k.startswith(('freq_indices', 'freqs_per_band', 'num_')) and 'rotary_embed' not in k}
w['meta.rotary_freqs'] = model.layers[0][0].layers[0][0].rotary_embed.freqs.detach().float().clone()  # same for time and freq
w['meta.freq_indices'] = model.freq_indices.to(torch.int32).contiguous()
w['meta.num_freqs_per_band'] = model.num_freqs_per_band.to(torch.int32).contiguous()
w['meta.num_bands_per_freq'] = model.num_bands_per_freq.to(torch.int32).contiguous()
save_file(w, f'{model_dir}/weights.safetensors', metadata={'source': ckpt, 'config': json.dumps(m)})
print('weights', len(w), sum(v.numel() for v in w.values()))

# reference taps on one full chunk (485100 samples) of a real mix, fp32 CPU
chunk = cfg['audio']['hop_length'] * (cfg['inference']['dim_t'] - 1)
x, sr = sf.read(mix_path, dtype='float32', always_2d=True)
assert sr == 44100 and x.shape[1] == 2 and x.shape[0] >= chunk, (sr, x.shape)
peak = np.abs(x).max()
if peak > 0.9: x = x * (0.9 / peak)
audio = torch.from_numpy(x[:chunk].T.copy())  # [2, chunk]
taps = {'input': audio}
hooks = []
def grab(name):
    def h(mod, inp, out): taps[name] = out.detach().float().contiguous()
    return h
hooks.append(model.band_split.register_forward_hook(grab('band_split')))
for i, (tt, ft) in enumerate(model.layers):
    hooks.append(tt.register_forward_hook(grab(f'layer{i}.time')))
    hooks.append(ft.register_forward_hook(grab(f'layer{i}.freq')))
hooks.append(model.mask_estimators[0].register_forward_hook(grab('mask')))
with torch.no_grad():
    stft = torch.stft(audio, n_fft=2048, hop_length=441, win_length=2048, window=torch.hann_window(2048), return_complex=True)
    taps['stft'] = torch.view_as_real(stft).contiguous()  # [2, 1025, T, 2]
    out = model(audio[None])[0]
taps['output'] = out.contiguous()
save_file({k: v.contiguous() for k, v in taps.items()}, taps_path)
print({k: tuple(v.shape) for k, v in taps.items()})
