"""Sen1Floods11 (Bonafilia et al., CVPRW 2020): 446 hand-labelled 512x512 Sentinel-2 L1C chips (water / not
water / no data) from 11 flood events, with official train / valid / test splits and a held-out Bolivia event.

Order of sources: a copy attached to Kaggle (/kaggle/input) -> the public GCS bucket gs://sen1floods11 ->
the Hugging Face mirror. Chips are reduced to the 6 bands used here and averaged to 20 m (256x256)."""
from __future__ import annotations

import logging
import re
import tarfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)
S2_ORDER = ["B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B10", "B11", "B12"]
SPLIT_FILES = {"train": "flood_train_data.csv", "valid": "flood_valid_data.csv", "test": "flood_test_data.csv",
               "bolivia": "flood_bolivia_data.csv"}


def chip_id(name: str):
    m = re.match(r"^(.+?_\d+)_(S2Hand|LabelHand|S1Hand|S1OtsuLabelHand|JRCWaterHand)", Path(str(name)).name)
    return m.group(1) if m else None


def find_root(dirs) -> Path | None:
    for d in dirs:
        d = Path(d)
        if not d.exists():
            continue
        for p in d.rglob("*_S2Hand.tif"):
            return p.parent.parent                       # .../HandLabeled (contains S2Hand/, LabelHand/)
    return None


def download_gcs(cfg, dest: Path, project_id: str = "") -> Path:
    from .gcp import public_gcs
    client = public_gcs(project_id)
    b = client.bucket(cfg.sen1floods_bucket)
    pre = cfg.sen1floods_prefix.strip("/")
    prefixes = [f"{pre}/data/flood_events/HandLabeled/S2Hand/", f"{pre}/data/flood_events/HandLabeled/LabelHand/",
                f"{pre}/splits/flood_handlabeled/"]
    blobs = [bl for p in prefixes for bl in client.list_blobs(b, prefix=p) if not bl.name.endswith("/")]
    if not blobs:
        raise RuntimeError(f"nothing listed under gs://{cfg.sen1floods_bucket}/{pre}")

    def get(bl):
        out = dest / bl.name[len(pre) + 1:]
        if out.exists() and out.stat().st_size == bl.size:
            return 0
        out.parent.mkdir(parents=True, exist_ok=True)
        bl.download_to_filename(str(out))
        return 1
    with ThreadPoolExecutor(16) as ex:
        n = sum(ex.map(get, blobs))
    log.info("Sen1Floods11: %d files listed, %d downloaded -> %s", len(blobs), n, dest)
    return dest / "data" / "flood_events" / "HandLabeled"


def download_hf(cfg, dest: Path) -> Path:
    from huggingface_hub import hf_hub_download
    f = hf_hub_download(cfg.sen1floods_hf, "sen1floods11_v1_1.tar.gz", repo_type="dataset", local_dir=str(dest))
    with tarfile.open(f) as t:
        t.extractall(dest, filter="data")
    root = find_root([dest])
    if root is None:
        raise RuntimeError("HF mirror extracted but no *_S2Hand.tif found")
    return root


def get_root(cfg, dest: Path, project_id: str = "") -> Path:
    root = find_root(cfg.local_dirs)
    if root is not None:
        log.info("Sen1Floods11 found locally: %s", root)
        return root
    try:
        return download_gcs(cfg, dest, project_id)
    except Exception as e:
        log.warning("GCS download failed (%s: %s) -> Hugging Face mirror", type(e).__name__, str(e)[:200])
        return download_hf(cfg, dest)


def read_splits(search: Path) -> dict:
    """chip id -> split, from the official CSVs (found anywhere under `search`)."""
    out = {}
    for split, fname in SPLIT_FILES.items():
        for f in Path(search).rglob(fname):
            df = pd.read_csv(f, header=None)
            for v in df.values.ravel():
                c = chip_id(v)
                if c:
                    out[c] = split
            break
    return out


def _down2(a, valid):
    """2x2 mean over valid pixels. a [C,H,W], valid [H,W] -> ([C,H/2,W/2], valid fraction [H/2,W/2])."""
    C, H, W = a.shape
    v = valid.reshape(H // 2, 2, W // 2, 2).astype(np.float32)
    s = (a * valid).reshape(C, H // 2, 2, W // 2, 2).sum((2, 4))
    n = v.sum((1, 3))
    return s / np.maximum(n, 1), n / 4


def load_chip(s2_path, label_path, bands, factor=2):
    import rasterio
    idx = [S2_ORDER.index(b) for b in bands]
    with rasterio.open(s2_path) as src:
        x = src.read([i + 1 for i in idx]).astype(np.float32)
    with rasterio.open(label_path) as src:
        y = src.read(1).astype(np.float32)
    ok = np.isfinite(x).all(0) & (x > 0).any(0)
    x = np.nan_to_num(x) / 10000.0
    lab_ok = (y == 0) | (y == 1)
    if factor == 2:
        x, _ = _down2(x, ok)
        ym, frac = _down2(np.where(lab_ok, y, 0)[None], lab_ok & ok)
        y = np.where(frac >= 0.5, (ym[0] >= 0.5).astype(np.int8), -1).astype(np.int8)
    else:
        y = np.where(lab_ok & ok, y, -1).astype(np.int8)
    return x.astype(np.float16), y


def build(cfg, root: Path, splits: dict, factor=2):
    s2 = {chip_id(p): p for p in Path(root).rglob("*_S2Hand.tif")}
    lab = {chip_id(p): p for p in Path(root).rglob("*_LabelHand.tif")}
    ids = sorted(set(s2) & set(lab))
    X, Y, rows = [], [], []
    for c in ids:
        x, y = load_chip(s2[c], lab[c], cfg.bands, factor)
        X.append(x); Y.append(y)
        v = y >= 0
        rows.append(dict(chip=c, country=c.split("_")[0], split=splits.get(c, "unlisted"),
                         valid_frac=float(v.mean()), water_frac=float((y == 1).sum() / max(v.sum(), 1))))
    meta = pd.DataFrame(rows)
    log.info("Sen1Floods11 chips: %s", meta.split.value_counts().to_dict())
    return np.stack(X), np.stack(Y), meta


def load(cfg, work: Path, store=None, project_id: str = ""):
    """-> X [N,6,H,W] float16 reflectance, Y [N,H,W] int8, meta. Cached as .npz (and in the bucket)."""
    cache = work / "data" / f"sen1floods11_{cfg.resolution}m.npz"
    key = f"data/{cache.name}"
    if not cache.exists() and store is not None and store.get(key, cache):
        log.info("Sen1Floods11 cache restored from bucket")
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        return z["X"], z["Y"], pd.DataFrame(z["meta"].tolist())
    root = get_root(cfg, work / "sen1floods11", project_id)
    splits = {}
    for up in list(root.parents)[:4]:                    # split CSVs sit a few levels above HandLabeled/
        splits = read_splits(up)
        if splits:
            break
    X, Y, meta = build(cfg, root, splits, factor=2 if cfg.resolution == 20 else 1)
    if not splits:                                       # no official CSVs -> reproducible split by event
        log.warning("official split CSVs not found -> random 60/20/20 split, Bolivia held out")
        r = np.random.default_rng(cfg.seed).random(len(meta))
        meta["split"] = np.where(meta.country == "Bolivia", "bolivia",
                                 np.where(r < .6, "train", np.where(r < .8, "valid", "test")))
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, X=X, Y=Y, meta=np.array(meta.to_dict("records"), dtype=object))
    if store is not None:
        store.put(cache, key)
    return X, Y, meta


def band_stats(X, Y, train_mask):
    x = X[train_mask].astype(np.float32)
    v = (Y[train_mask] >= 0)[:, None]
    n = v.sum()
    mean = (x * v).sum((0, 2, 3)) / n
    std = np.sqrt((((x - mean[None, :, None, None]) ** 2) * v).sum((0, 2, 3)) / n)
    return mean.astype(np.float32), np.maximum(std, 1e-3).astype(np.float32)
