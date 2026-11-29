"""Sen1Floods11 -> U-Net water model (resumable) -> evaluation vs MNDWI -> Sentinel-2 scene search (BigQuery)
-> yearly dry-season composites + water maps (cached per river-year) -> bank erosion -> maps, tables, report."""
from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import change, report, sen1floods
from .config import Config
from .train import evaluate, history, train

log = logging.getLogger("river")


def _hf_token(cfg):
    try:
        from kaggle_secrets import UserSecretsClient
        return UserSecretsClient().get_secret(cfg.hf_token_secret)
    except Exception:
        return os.environ.get(cfg.hf_token_secret)


def run(cfg: Config, source=None) -> dict:
    t0 = time.time()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", force=True)
    for noisy in ("httpx", "httpcore", "huggingface_hub", "urllib3", "filelock", "rasterio", "matplotlib", "PIL",
                  "google"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    out = Path(cfg.work_dir)
    for d in ("figures", "model", "report", "tables"):
        (out / d).mkdir(parents=True, exist_ok=True)
    store = None
    if cfg.project_id or cfg.local_store:
        from .store import make_store
        store = make_store(cfg)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # %% Sen1Floods11 training data | All 446 hand-labelled Sentinel-2 chips (official splits, Bolivia held out), 6 bands, averaged to 20 m. Cached in the bucket after the first run.
    # show: meta.groupby("split").agg(chips=("chip", "count"), countries=("country", "nunique"), water_frac=("water_frac", "mean"), valid_frac=("valid_frac", "mean"))
    X, Y, meta = sen1floods.load(cfg, out, store, cfg.project_id)
    mean, std = sen1floods.band_stats(X, Y, (meta.split == "train").values)

    # %% Train the U-Net (resumable) | BCE + Dice, no-data ignored. Every epoch is checkpointed to the bucket; a stopped session continues from the last one. The table lists all epochs, also those loaded from the checkpoint (★ = best validation IoU).
    # show: history(out / "ckpt").tail(12)
    model, best_epoch = train(cfg, X, Y, meta, mean, std, out / "ckpt", store, device)
    md = out / "model"
    torch.save({"state_dict": {k: v.cpu() for k, v in model.state_dict().items()}, "encoder": cfg.encoder,
                "bands": list(cfg.bands), "resolution_m": cfg.resolution, "mean": mean, "std": std,
                "threshold": cfg.water_threshold, "input": "Sentinel-2 L1C TOA reflectance (DN/10000, offset removed)",
                "best_epoch": best_epoch}, md / "s2_water_unet.pth")

    # %% Evaluate | Pixel IoU / F1 on the held-out test chips and the unseen Bolivia event, against MNDWI water-index baselines.
    # show: seg
    # show: by_country
    seg, by_country = evaluate(model, X, Y, meta, list(cfg.bands), device)
    seg.to_csv(out / "tables" / "segmentation.csv", index=False)
    by_country.to_csv(out / "tables" / "segmentation_by_country.csv", index=False)
    report.seg_plot(seg, out / "figures" / "segmentation.png")
    meta_counts = meta.split.value_counts().to_dict()
    del X, Y

    # %% Sentinel-2 scenes + yearly water maps | Per river: dry-season scenes from the BigQuery index (newer years by listing the public bucket), best date per year, gaps filled, clouds screened, then the U-Net. Each river-year is cached in the bucket, so a restart skips finished years.
    # show: years
    if source is None:
        from .scenes import GcpSource
        source = GcpSource(cfg, cfg.project_id)
    from .maps import river_years
    years, maps = [], {}
    for key in cfg.rivers:
        rows, water, valid, dst, f = river_years(cfg, key, source, model, out, store, device)
        years.append(rows)
        maps[key] = (water, valid, dst, f)
    years = pd.concat(years, ignore_index=True)
    years.to_csv(out / "tables" / "composites.csv", index=False)

    # %% Bank erosion | Main channel → banks across a fixed river axis → land that entered the river corridor between usable years, by bank and by 5 km reach.
    # show: pairs
    yl, pl, rl = [], [], []
    px = float(cfg.resolution)
    for key, (water, valid, dst, f) in maps.items():
        if len(water) < 2:
            log.warning("%s: fewer than two usable years", key)
            continue
        yearly, pairs, reach, cor, axis, good, _ = change.analyse(water, valid, px, cfg)
        yearly = yearly.assign(river=key, used=yearly.year.isin(good))
        yearly = yearly.merge(years[years.river == key][["year", "dates", "n_dates"]], on="year", how="left")
        yl.append(yearly); pl.append(pairs.assign(river=key)); rl.append(reach.assign(river=key))
        name = cfg.rivers[key]["name"]
        if len(good) >= 2:
            report.change_map(name, out / "thumbs" / f"{key}_{good[-1]}.png", cor[good[0]], cor[good[-1]], good[0],
                              good[-1], f, out / "figures" / f"change_{key}.png")
        report.year_strip(name, water, valid, sorted(water), f, out / "figures" / f"years_{key}.png")
    yearly = pd.concat(yl, ignore_index=True) if yl else pd.DataFrame(columns=["river", "year"])
    pairs = pd.concat(pl, ignore_index=True) if pl else pd.DataFrame(columns=["river", "span"])
    reach = pd.concat(rl, ignore_index=True) if rl else pd.DataFrame()
    for n, d in (("yearly", yearly), ("erosion_pairs", pairs), ("reach_erosion", reach)):
        d.to_csv(out / "tables" / f"{n}.csv", index=False)
    if len(yearly):
        report.areas_plot(yearly, out / "figures" / "areas.png")
    if len(reach):
        report.reach_plot(reach, out / "figures" / "reaches.png")

    # %% Export + report | `.pth` water model, maps, tables, report; optional Hub upload; copy to the bucket.
    summary = dict(best_epoch=best_epoch, segmentation=seg.to_dict("records"), composites=len(years),
                   erosion=pairs.to_dict("records"), runtime_min=round((time.time() - t0) / 60, 1),
                   config=cfg.to_dict())
    (out / "metrics.json").write_text(json.dumps(summary, indent=1, default=str))
    report.build(out, summary, seg, by_country, meta_counts, yearly, pairs, reach)
    import shutil
    (out / "report" / "thumbs").mkdir(parents=True, exist_ok=True)
    for t in (out / "thumbs").glob("*.png"):
        shutil.copy(t, out / "report" / "thumbs" / t.name)
    for n in ("yearly", "erosion_pairs", "reach_erosion", "segmentation"):
        shutil.copy(out / "tables" / f"{n}.csv", out / "report" / f"{n}.csv")
    tok_hf = _hf_token(cfg)
    if tok_hf and (cfg.hub_model_repo or cfg.hub_space_repo):
        from .hub import push_all
        summary["hub"] = push_all(cfg, out, tok_hf)
    if store is not None:
        store.put_dir(out / "report", f"runs/{cfg.run_name}/report")
        store.put(md / "s2_water_unet.pth", f"runs/{cfg.run_name}/model/s2_water_unet.pth")
    u = seg[(seg.model == "U-Net") & (seg.split == "test")]
    log.info("DONE in %.1f min | test IoU %.3f | erosion rows %d", summary["runtime_min"],
             float(u.iou.iloc[0]) if len(u) else float("nan"), len(pairs))
    return summary
