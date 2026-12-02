"""Data prep + sliding-window inference shared by training and change detection."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import config
from src.unet import UNet


def device():
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def norm_stats(arrays, valid_masks):
    vals = [a[:, v] for a, v in zip(arrays, valid_masks)]
    cat = np.concatenate(vals, axis=1)
    cat = cat[:, np.all(np.isfinite(cat), axis=0)]
    return cat.mean(1).astype(np.float32), cat.std(1).astype(np.float32)


def normalise(refl, mean, std):
    x = (refl - mean[:, None, None]) / std[:, None, None]
    finite = np.all(np.isfinite(x), axis=0)
    x = np.where(np.isfinite(x), x, 0).astype(np.float32)
    return x, finite


def load_model(path=None):
    path = path or (config.DATA_PROCESSED / "unet_best.pt")
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = UNet(cin=len(config.BANDS), base=ck["base"])
    m.load_state_dict(ck["state"])
    m.eval()
    return m, np.array(ck["mean"], np.float32), np.array(ck["std"], np.float32), ck


@torch.no_grad()
def predict_scene(model, x, tile=256, margin=32, dev=None, batch=8):
    """x: (C, H, W) normalised. Returns forest probability (H, W). Uses only the
    centre (tile - 2*margin) of each window to avoid edge artefacts."""
    dev = dev or device()
    model = model.to(dev)
    C, H, W = x.shape
    step = tile - 2 * margin
    Hp = int(np.ceil((H + 2 * margin) / step) * step + 2 * margin)
    Wp = int(np.ceil((W + 2 * margin) / step) * step + 2 * margin)
    xp = np.zeros((C, Hp, Wp), np.float32)
    xp[:, margin:margin + H, margin:margin + W] = x
    out = np.zeros((Hp, Wp), np.float32)
    coords = [(y, xx) for y in range(0, Hp - tile + 1, step) for xx in range(0, Wp - tile + 1, step)]
    for i in range(0, len(coords), batch):
        cs = coords[i:i + batch]
        bt = torch.from_numpy(np.stack([xp[:, y:y + tile, xx:xx + tile] for y, xx in cs])).to(dev)
        p = torch.sigmoid(model(bt))[:, 0].cpu().numpy()
        for (y, xx), pp in zip(cs, p):
            out[y + margin:y + tile - margin, xx + margin:xx + tile - margin] = pp[margin:tile - margin, margin:tile - margin]
    return out[margin:margin + H, margin:margin + W]


def prob_cache_key(checkpoint_path, composite_path):
    """Identity of a prediction: which checkpoint, applied to which composite file. Keying on
    checkpoint age alone reused stale predictions after composites were rebuilt."""
    parts = []
    for p in (Path(checkpoint_path), Path(composite_path)):
        st = p.stat()
        parts.append(f"{p.name}:{st.st_size}:{st.st_mtime_ns}")
    return hashlib.md5("|".join(parts).encode()).hexdigest()[:10]


def prob_cache_path(key):
    from src.products import composite_path
    k = prob_cache_key(config.DATA_PROCESSED / "unet_best.pt", composite_path(key))
    return config.DATA_INTERIM / f"unet_prob_{key}_{k}.npy"


def save_json(path, obj):
    path.write_text(json.dumps(obj, indent=1, default=float))
