"""Per river and year: composite -> U-Net water probability, cached as small GeoTIFF + thumbnail (local + bucket)."""
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from .model import predict_tiles
from .scenes import composite, grid, load_tif, plan, save_tif

log = logging.getLogger(__name__)
NODATA = 255                                         # water probability stored as uint8 0..200 (0.5 % steps)


def thumb_factor(shape, max_px=1600):
    return max(1, int(np.ceil(max(shape) / max_px)))


def false_colour(x, bands, f):
    """SWIR1 / NIR / red composite (water = dark blue, sand = bright, vegetation = green) as uint8 RGB."""
    idx = [bands.index(b) for b in ("B11", "B08", "B04")]
    rgb = np.stack([x[i, ::f, ::f] for i in idx], -1)
    rgb = np.clip(np.nan_to_num(rgb) / 0.35, 0, 1) ** 0.8
    return (rgb * 255).astype(np.uint8)


def _get(store, f: Path, key: str) -> bool:
    return f.exists() or (store is not None and store.get(key, f))


def river_years(cfg, key, source, model, out: Path, store=None, device=None):
    """-> (scene plan, per-year rows, water dict, valid dict, grid)."""
    from PIL import Image
    r = cfg.rivers[key]
    dst = grid(r["bbox"], r["epsg"], cfg.resolution)
    transform, crs, shape = dst
    f = thumb_factor(shape)
    gran = dates = None
    rows, water, valid = [], {}, {}
    for year in cfg.years:
        wf = out / "water" / f"{key}_{year}.tif"
        tf = out / "thumbs" / f"{key}_{year}.png"
        jf = out / "water" / f"{key}_{year}.json"
        cached = all(_get(store, p, f"maps/{p.parent.name}/{p.name}") for p in (wf, tf, jf))
        if not cached:
            if gran is None:                                         # search once per river, only if needed
                gran = source.search(r["bbox"], cfg.years)
                dates = plan(gran, cfg)
                (out / "tables").mkdir(parents=True, exist_ok=True)
                gran.to_csv(out / "tables" / f"scenes_{key}.csv", index=False)
            d = dates[dates.year == year] if len(dates) else dates
            if not len(d):
                rows.append(dict(river=key, year=year, status="no dry-season scene"))
                continue
            x, used, info = composite(cfg, source, gran[gran.year == year], d, dst, out / "tmp")
            valid_px = np.isfinite(x).all(0)
            prob = predict_tiles(model, np.nan_to_num(x).astype(np.float32), device=device) if valid_px.any() else \
                np.zeros(shape, np.float32)
            q = np.where(valid_px, np.round(prob * 200), NODATA).astype(np.uint8)
            save_tif(wf, q, transform, crs, nodata=NODATA, dtype="uint8")
            tf.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(false_colour(x, list(cfg.bands), f)).save(tf, optimize=True)
            jf.write_text(json.dumps(dict(river=key, year=year, dates=info, valid=float(valid_px.mean())), indent=1))
            if store is not None:
                for p in (wf, tf, jf):
                    store.put(p, f"maps/{p.parent.name}/{p.name}")
            del x
        q = load_tif(wf)[0][0]
        info = json.loads(jf.read_text())
        valid[year] = q != NODATA
        water[year] = valid[year] & (q >= cfg.water_threshold * 200)
        rows.append(dict(river=key, year=year, status="ok", dates=", ".join(i["date"] for i in info["dates"] if i["added"] > 0),
                         n_dates=sum(i["added"] > 0 for i in info["dates"]), valid_frac=info["valid"]))
    return pd.DataFrame(rows), water, valid, dst, f
