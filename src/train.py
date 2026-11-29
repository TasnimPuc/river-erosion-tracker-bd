"""U-Net training on Sen1Floods11 (BCE + Dice, no-data ignored). Checkpoint after every epoch -> bucket,
so a stopped session resumes at the next epoch; the best epoch (validation IoU) is kept."""
from __future__ import annotations

import hashlib
import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .model import WaterUNet

log = logging.getLogger(__name__)


def fingerprint(cfg, n_train) -> str:
    s = json.dumps(dict(enc=cfg.encoder, w=cfg.encoder_weights, bands=list(cfg.bands), res=cfg.resolution,
                        lr=cfg.lr, bs=cfg.batch_size, crop=cfg.crop, seed=cfg.seed, n=int(n_train)), sort_keys=True)
    return hashlib.sha1(s.encode()).hexdigest()[:8]


def _augment(x, y, crop, rng):
    n, c, h, w = x.shape
    xs, ys = [], []
    for k in range(n):
        i, j = rng.integers(0, h - crop + 1), rng.integers(0, w - crop + 1)
        a, b = x[k, :, i:i + crop, j:j + crop], y[k, i:i + crop, j:j + crop]
        r = rng.integers(4)
        a, b = np.rot90(a, r, (1, 2)), np.rot90(b, r)
        if rng.random() < .5:
            a, b = a[:, :, ::-1], b[:, ::-1]
        xs.append(a); ys.append(b)
    return np.ascontiguousarray(np.stack(xs)), np.ascontiguousarray(np.stack(ys))


def loss_fn(logits, y):
    m = (y >= 0).float()
    t = y.clamp(min=0).float()
    bce = (F.binary_cross_entropy_with_logits(logits.float(), t, reduction="none") * m).sum() / m.sum().clamp(min=1)
    p = torch.sigmoid(logits.float()) * m
    dice = 1 - (2 * (p * t).sum() + 1) / (p.sum() + (t * m).sum() + 1)
    return bce + dice


def confusion(prob, y, thr=0.5):
    v = y >= 0
    p, t = (prob >= thr)[v], (y == 1)[v]
    return np.array([(p & t).sum(), (p & ~t).sum(), (~p & t).sum(), (~p & ~t).sum()], np.int64)


def scores(cm) -> dict:
    tp, fp, fn, tn = (int(v) for v in cm)
    return dict(iou=tp / max(tp + fp + fn, 1), f1=2 * tp / max(2 * tp + fp + fn, 1),
                precision=tp / max(tp + fp, 1), recall=tp / max(tp + fn, 1), accuracy=(tp + tn) / max(tp + fp + fn + tn, 1),
                pixels=tp + fp + fn + tn)


@torch.no_grad()
def predict(model, X, batch=16, device=None):
    device = device or next(model.parameters()).device
    out = []
    for b in range(0, len(X), batch):
        t = torch.as_tensor(X[b:b + batch].astype(np.float32), device=device)
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            out.append(torch.sigmoid(model(t).float()).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0,) + X.shape[2:], np.float32)


def _save(path, obj):
    tmp = Path(str(path) + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def train(cfg, X, Y, meta, mean, std, out_dir: Path, store=None, device=None):
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tr, va = (meta.split == "train").values, (meta.split == "valid").values
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    model = WaterUNet(cfg.encoder, cfg.encoder_weights, len(cfg.bands), mean, std).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=1e-4)
    steps = int(-(-tr.sum() // cfg.batch_size))
    total = max(cfg.epochs * steps, 1)

    def lr_at(step):                                     # warm-up 10 %, cosine to 1 % (stateless -> epochs may change)
        w = max(1, int(0.1 * total))
        f = step / w if step < w else 0.01 + 0.99 * 0.5 * (1 + np.cos(np.pi * min(1.0, (step - w) / max(total - w, 1))))
        return cfg.lr * f
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    ck_key = f"ckpt/{cfg.run_name}-{fingerprint(cfg, tr.sum())}/last.pt"
    local = out_dir / "last.pt"
    ep0, hist, best = 0, [], {"iou": -1.0, "epoch": 0, "state_dict": None}
    if not local.exists() and store is not None and store.get(ck_key, local):
        log.info("RESUME: checkpoint downloaded from %s", store.uri(ck_key))
    if local.exists():
        ck = torch.load(local, map_location=device, weights_only=False)
        model.load_state_dict(ck["state_dict"]); opt.load_state_dict(ck["optim"])
        scaler.load_state_dict(ck["scaler"])
        ep0, hist, best = ck["epoch"], ck["history"], ck["best"]
        rng.bit_generator.state = ck["rng"]
        log.info("loaded checkpoint: %d of %d epochs already done", ep0, cfg.epochs)
    for h in hist:
        h["source"] = "checkpoint"
    Xtr, Ytr, Xva, Yva = X[tr], Y[tr], X[va], Y[va]
    for ep in range(ep0 + 1, cfg.epochs + 1):
        t0 = time.time()
        model.train()
        perm = rng.permutation(len(Xtr))
        tl, nb = 0.0, 0
        for b in range(0, len(perm), cfg.batch_size):
            j = perm[b:b + cfg.batch_size]
            xb, yb = _augment(Xtr[j].astype(np.float32), Ytr[j], min(cfg.crop, Xtr.shape[-1]), rng)
            xb, yb = torch.as_tensor(xb, device=device), torch.as_tensor(yb.astype(np.int64), device=device)
            with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                logits = model(xb)
            loss = loss_fn(logits, yb)
            for g in opt.param_groups:
                g["lr"] = lr_at((ep - 1) * steps + nb)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update()
            tl += loss.item(); nb += 1
        model.eval()
        pv = predict(model, Xva, device=device)
        s = scores(confusion(pv, Yva))
        row = dict(epoch=ep, train_loss=tl / max(nb, 1), val_iou=s["iou"], val_f1=s["f1"], sec=round(time.time() - t0, 1),
                   source="this session")
        hist.append(row)
        if s["iou"] > best["iou"]:
            best = {"iou": s["iou"], "epoch": ep,
                    "state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
        log.info("epoch %d/%d loss %.4f val IoU %.4f (best %.4f @ %d) %.1fs", ep, cfg.epochs, row["train_loss"],
                 s["iou"], best["iou"], best["epoch"], row["sec"])
        if ep % cfg.ckpt_every == 0 or ep == cfg.epochs:
            _save(local, dict(epoch=ep, state_dict=model.state_dict(), optim=opt.state_dict(),
                              scaler=scaler.state_dict(), history=hist, best=best, rng=rng.bit_generator.state))
            if store is not None:
                store.put(local, ck_key)
    h = pd.DataFrame(hist)
    if len(h):
        h["best"] = np.where(h.epoch == best["epoch"], "★", "")
    h.to_csv(out_dir / "history.csv", index=False)
    if best["state_dict"] is not None:
        model.load_state_dict(best["state_dict"])
        log.info("best epoch reloaded: %d (val IoU %.4f)", best["epoch"], best["iou"])
    return model.eval(), best["epoch"]


def history(out_dir) -> pd.DataFrame:
    f = Path(out_dir) / "history.csv"
    return pd.read_csv(f) if f.exists() else pd.DataFrame({"info": ["no training history yet"]})


def evaluate(model, X, Y, meta, bands, device=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Pixel metrics per split for the U-Net and two MNDWI baselines (fixed 0 and per-chip Otsu); per-country for the U-Net."""
    from .model import mndwi, otsu
    prob = predict(model, X, device=device)
    rows, crow = [], []
    nd = np.stack([mndwi(x, bands) for x in X])
    for split in ("valid", "test", "bolivia"):
        m = (meta.split == split).values
        if not m.any():
            continue
        cm_u = sum(confusion(prob[i], Y[i]) for i in np.flatnonzero(m))
        cm_0 = sum(confusion(nd[i], Y[i], 0.0) for i in np.flatnonzero(m))
        cm_o = sum(confusion(nd[i], Y[i], otsu(nd[i][Y[i] >= 0])) for i in np.flatnonzero(m))
        for name, cm in (("U-Net", cm_u), ("MNDWI > 0", cm_0), ("MNDWI Otsu (per chip)", cm_o)):
            rows.append(dict(model=name, split=split, chips=int(m.sum()), **scores(cm)))
    test = (meta.split.isin(["test", "bolivia"])).values
    for c, d in meta[test].groupby("country"):
        cm = sum(confusion(prob[i], Y[i]) for i in d.index)
        crow.append(dict(country=c, chips=len(d), **scores(cm)))
    return pd.DataFrame(rows), pd.DataFrame(crow)
