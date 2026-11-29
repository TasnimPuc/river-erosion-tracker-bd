"""U-Net water segmenter (segmentation_models_pytorch) with the band normalisation inside the model,
so it takes raw L1C top-of-atmosphere reflectance (DN / 10000) in the order of cfg.bands."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


class WaterUNet(nn.Module):
    def __init__(self, encoder="resnet34", encoder_weights="imagenet", in_ch=6, mean=None, std=None):
        super().__init__()
        import segmentation_models_pytorch as smp
        self.net = smp.Unet(encoder_name=encoder, encoder_weights=encoder_weights or None, in_channels=in_ch,
                            classes=1)
        self.register_buffer("mean", torch.tensor(mean if mean is not None else np.zeros(in_ch), dtype=torch.float32))
        self.register_buffer("std", torch.tensor(std if std is not None else np.ones(in_ch), dtype=torch.float32))

    def forward(self, x):                                       # x: reflectance [B,C,H,W]
        x = (x - self.mean[None, :, None, None]) / self.std[None, :, None, None]
        return self.net(x).squeeze(1)                           # logits [B,H,W]


def load_model(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    m = WaterUNet(ck["encoder"], None, len(ck["bands"]), ck["mean"], ck["std"])
    m.load_state_dict(ck["state_dict"])
    return m.to(device).eval(), ck


@torch.no_grad()
def predict_tiles(model, x: np.ndarray, tile=512, overlap=64, batch=8, device=None) -> np.ndarray:
    """Sliding-window water probability for a large [C,H,W] reflectance array (float16/32) -> [H,W] float32."""
    device = device or next(model.parameters()).device
    device = torch.device(device)
    C, H, W = x.shape
    o, step = overlap, tile - 2 * overlap
    ni, nj = -(-H // step), -(-W // step)
    xp = np.pad(x, ((0, 0), (o, ni * step + o - H), (o, nj * step + o - W)), mode="reflect")
    out = np.zeros((ni * step, nj * step), np.float32)
    coords = [(i * step, j * step) for i in range(ni) for j in range(nj)]
    for b in range(0, len(coords), batch):
        cs = coords[b:b + batch]
        t = torch.as_tensor(np.stack([xp[:, i:i + tile, j:j + tile] for i, j in cs]).astype(np.float32), device=device)
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            p = torch.sigmoid(model(t).float()).cpu().numpy()
        for (i, j), pi in zip(cs, p):
            out[i:i + step, j:j + step] = pi[o:o + step, o:o + step]
    return out[:H, :W]


def mndwi(x, bands):
    g, s = x[bands.index("B03")].astype(np.float32), x[bands.index("B11")].astype(np.float32)
    return (g - s) / np.maximum(g + s, 1e-6)


def otsu(v):
    v = v[np.isfinite(v)]
    if v.size < 10 or v.min() == v.max():
        return 0.0
    from skimage.filters import threshold_otsu
    return float(threshold_otsu(v))
