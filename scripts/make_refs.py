"""Projection reference points (experiment B) and real-audio signal statistics from ESC-50.

ref_silence.pt : VAE latent of an all-zero mel
ref_mean.pt    : mean latent of real clips, averaged over clips and time (frequency profile kept)
Real clips are 5 s; they are repeated to 10.24 s so that padding silence does not bias the mean.
Also re-synthesizes the clips with the Auffusion vocoder -> runs/esc50_vocoded/ (reference statistics).
"""
import io, json, random, zipfile
from pathlib import Path

import numpy as np, soundfile as sf, torch, torchaudio

from common import ROOT, now, write_json
from src.pipeline_apg import SR, UPSTREAM, load_pipeline  # noqa: F401  (adds upstream to sys.path)

N = 500
out = ROOT / "data" / "reference"
Z = zipfile.ZipFile(out / "ESC-50-master.zip")
names = sorted(n for n in Z.namelist() if n.endswith(".wav"))
random.Random(0).shuffle(names)

pipe = load_pipeline(dtype=torch.float32)  # before the librosa stand-in, transformers probes for librosa
from auffusion_pipeline import normalize_spectrogram  # noqa: E402
# The upstream converter needs librosa for two functions only. The generation environment has no librosa, so equivalents
# are supplied here (checked against librosa: mel filter bank and peak normalization agree to float precision).
import sys, types  # noqa: E402

_l, _f, _u = types.ModuleType("librosa"), types.ModuleType("librosa.filters"), types.ModuleType("librosa.util")
_f.mel = lambda sr, n_fft, n_mels, fmin, fmax: torchaudio.functional.melscale_fbanks(
    n_fft // 2 + 1, fmin, fmax, n_mels, sr, norm="slaney", mel_scale="slaney").T.numpy()
_u.normalize = lambda x: x / np.abs(x).max()
_l.filters, _l.util = _f, _u
sys.modules.update({"librosa": _l, "librosa.filters": _f, "librosa.util": _u})
from converter import get_mel_spectrogram_from_audio  # noqa: E402

dev, sf_ = pipe._execution_device, pipe.vae.config.scaling_factor


@torch.no_grad()
def enc(img01):  # [3,256,1024] in [0,1]
    return pipe.vae.encode((img01[None] * 2 - 1).to(dev)).latent_dist.mode() * sf_


sil = enc(torch.zeros(3, 256, 1024))
torch.save(sil.cpu(), out / "ref_silence.pt")
wd = ROOT / "runs" / "esc50_vocoded"
(wd / "wav").mkdir(parents=True, exist_ok=True); (wd / "mel").mkdir(exist_ok=True)
acc, used, skipped, level = 0, [], [], []
for n in names:
    if len(used) == N:
        break
    x, sr = sf.read(io.BytesIO(Z.read(n)), dtype="float32")
    x = torchaudio.functional.resample(torch.from_numpy(x), sr, SR)
    if float(x.abs().max()) < 1e-3 or float((x.abs() < 1e-5).float().mean()) > 0.2:  # ESC-50 pads short events with digital silence
        skipped.append(n); continue
    x = x.repeat(3)[: 1024 * 160 + 1024]
    r = get_mel_spectrogram_from_audio(x.numpy(), device=dev)
    mel = (r[1] if isinstance(r, (tuple, list)) else r)
    mel = mel.reshape(mel.shape[-2], mel.shape[-1])[:, :1024].float()
    img = normalize_spectrogram(mel[None].cpu())
    acc = acc + enc(img).double().mean(dim=-1, keepdim=True).cpu()
    key = f"{Path(n).stem}__s0__real"
    with torch.no_grad():
        w = pipe.vocoder(mel[None].to(dev)).squeeze().float()[: 10 * SR].cpu().numpy()
    sf.write(wd / "wav" / f"{key}.wav", w, SR, subtype="FLOAT")
    np.save(wd / "mel" / f"{key}__raw.npy", torch.flip(img[0], [0]).numpy().astype(np.float32))
    used.append(n); level.append(float(img.mean()))
m = (acc / len(used)).float()
torch.save(m, out / "ref_mean.pt")
info = {"time": now(), "n_used": len(used), "n_skipped": len(skipped), "used": used, "mean_mel_level": float(np.mean(level)),
        "silence_latent_channel_mean": sil.mean(dim=(-1, -2)).flatten().tolist(), "mean_latent_channel_mean": m.mean(dim=(-1, -2)).flatten().tolist(),
        "silence_norm": float(sil.norm()), "mean_norm": float(m.expand(1, 4, 32, 128).norm())}
write_json(out / "refs.json", info); write_json(ROOT / "results" / "refs.json", info)
write_json(ROOT / "prompts" / "esc50_ids.json", [{"id": Path(n).stem, "type": "real", "text": "a sound"} for n in used])
print({k: v for k, v in info.items() if k != "used"})
