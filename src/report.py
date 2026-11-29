from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pandas as pd


def _t(df):
    f = lambda v: "–" if isinstance(v, float) and np.isnan(v) else (f"{v:.3f}" if isinstance(v, float) else str(v))
    return "\n".join(["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)] +
                     ["| " + " | ".join(f(v) for v in r) + " |" for r in df.itertuples(index=False)])


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _down(m, f):
    if f == 1:
        return m
    H, W = m.shape
    h, w = -(-H // f), -(-W // f)
    p = np.zeros((h * f, w * f), bool)
    p[:H, :W] = m
    return p.reshape(h, f, w, f).any((1, 3))


def change_map(name, thumb_path, cor0, cor1, y0, y1, f, path):
    from PIL import Image
    plt = _plt()
    bg = np.asarray(Image.open(thumb_path).convert("RGB")).astype(np.float32) / 255
    c0, c1 = _down(cor0, f)[:bg.shape[0], :bg.shape[1]], _down(cor1, f)[:bg.shape[0], :bg.shape[1]]
    ero, acc = c1 & ~c0, c0 & ~c1
    img = bg * 0.75
    img[ero] = [0.85, 0.1, 0.1]
    img[acc] = [0.1, 0.75, 0.2]
    from scipy import ndimage as ndi
    edge0 = c0 & ~ndi.binary_erosion(c0)
    img[edge0] = [1, 1, 1]
    h, w = img.shape[:2]
    fig, ax = plt.subplots(figsize=(6, 6 * h / w) if h < w else (6 * w / h + 1.2, 6))
    ax.imshow(img); ax.axis("off")
    ax.set_title(f"{name}: bank erosion {y0}→{y1}\nred = eroded land, green = new land, white = {y0} banks", fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=170); plt.close(fig)


def year_strip(name, water, valid, years, f, path):
    plt = _plt()
    n = len(years)
    if not n:
        return
    fig, axs = plt.subplots(1, n, figsize=(1.35 * n, 3.6))
    axs = np.atleast_1d(axs)
    for ax, y in zip(axs, years):
        w, v = _down(water[y], f * 2), _down(~valid[y], f * 2)
        img = np.full(w.shape + (3,), 0.93)
        img[w] = [0.15, 0.35, 0.8]
        img[v & ~w] = [0.6, 0.6, 0.6]
        ax.imshow(img); ax.set_title(str(y), fontsize=8); ax.axis("off")
    fig.suptitle(f"{name}: dry-season water (U-Net), grey = no data", fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def areas_plot(yearly: pd.DataFrame, path):
    plt = _plt()
    rivers = yearly.river.unique()
    fig, axs = plt.subplots(1, len(rivers), figsize=(5.5 * len(rivers), 3.6), squeeze=False)
    for ax, r in zip(axs[0], rivers):
        d = yearly[(yearly.river == r) & yearly.used.fillna(False)]
        for c, lbl in (("corridor_km2", "river corridor (banks)"), ("water_km2", "water"), ("char_land_km2", "chars")):
            if c in d:
                ax.plot(d.year, d[c], "o-", ms=3, label=lbl)
        ax.set_title(r); ax.set_ylabel("km²"); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def reach_plot(reach: pd.DataFrame, path):
    plt = _plt()
    rivers = reach.river.unique() if len(reach) else []
    if not len(rivers):
        return
    fig, axs = plt.subplots(len(rivers), 1, figsize=(9, 3.2 * len(rivers)), squeeze=False)
    for ax, r in zip(axs[:, 0], rivers):
        d = reach[reach.river == r]
        ax.bar(d.km_from, d.eroded_right_km2, width=d.km_to - d.km_from, align="edge", label="right bank", color="#c0392b")
        ax.bar(d.km_from, -d.eroded_left_km2, width=d.km_to - d.km_from, align="edge", label="left bank", color="#e67e22")
        ax.axhline(0, color="k", lw=.6)
        ax.set_title(f"{r}: land eroded {int(d.year0.iloc[0])}→{int(d.year1.iloc[0])} per reach (right up, left down)")
        ax.set_xlabel("km downstream from the top of the study reach"); ax.set_ylabel("km²"); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def seg_plot(res: pd.DataFrame, path):
    plt = _plt()
    p = res.pivot(index="split", columns="model", values="iou")
    ax = p.plot.bar(figsize=(6.5, 3.4), rot=0)
    ax.set_ylabel("water IoU"); ax.set_ylim(0, 1); ax.set_title("Sen1Floods11 hand-labelled chips")
    ax.legend(fontsize=7)
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


def build(out: Path, s, seg, by_country, meta_counts, yearly, pairs, reach) -> str:
    rep = out / "report"
    (rep / "figures").mkdir(parents=True, exist_ok=True)
    for f in (out / "figures").glob("*.png"):
        shutil.copy(f, rep / "figures" / f.name)
    cfg = s["config"]
    blocks = []
    for r, info in cfg["rivers"].items():
        p = pairs[(pairs.river == r)] if len(pairs) else pairs
        fl = p[p.span == "first→last"] if len(p) else p
        head = ""
        if len(fl):
            x = fl.iloc[0]
            head = (f"**{int(x.year0)}→{int(x.year1)}: {x.eroded_right_km2 + x.eroded_left_km2:.1f} km² of mainland "
                    f"eroded** (right bank {x.eroded_right_km2:.1f}, left bank {x.eroded_left_km2:.1f}); "
                    f"{x.accreted_right_km2 + x.accreted_left_km2:.1f} km² accreted.")
        y = yearly[yearly.river == r]
        blocks.append(f"""### {info['name']}
{head}

![change](figures/change_{r}.png)
![years](figures/years_{r}.png)

Year by year (`used` = composite valid on ≥{cfg['min_valid']:.0%} of the river area):

{_t(y[[c for c in ('year', 'dates', 'valid_frac', 'used', 'water_km2', 'corridor_km2', 'char_land_km2', 'mean_width_km') if c in y.columns]])}

Bank erosion between consecutive usable years:

{_t(p[[c for c in ('span', 'year0', 'year1', 'eroded_right_km2', 'eroded_left_km2', 'accreted_right_km2', 'accreted_left_km2', 'mean_right_bank_shift_m', 'mean_left_bank_shift_m') if c in p.columns]]) if len(p) else '–'}
""")
    top = reach.assign(eroded_km2=reach.eroded_right_km2 + reach.eroded_left_km2).nlargest(10, "eroded_km2") \
        if len(reach) else reach
    md = f"""# Results — Padma & Jamuna bank erosion from Sentinel-2

**Water model.** U-Net ({cfg['encoder']} encoder) trained on all Sen1Floods11 hand-labelled Sentinel-2 chips of the
official train split ({meta_counts.get('train', 0)} chips; valid {meta_counts.get('valid', 0)}, test {meta_counts.get('test', 0)},
Bolivia {meta_counts.get('bolivia', 0)} held out), bands {', '.join(cfg['bands'])} at {cfg['resolution']} m. Best epoch {s['best_epoch']}.

{_t(seg)}

![segmentation](figures/segmentation.png)

Held-out chips by country (test + Bolivia):

{_t(by_country)}

**River maps.** For every year {min(cfg['years'])}–{max(cfg['years'])}: the best dry-season (months {', '.join(map(str, cfg['months']))}) Sentinel-2 L1C date
(tile cloud ≤ {cfg['max_cloud']:g} %, closest to day {cfg['target_doy']}) found via the BigQuery index (newer dates by listing the public
bucket), gaps filled from up to {cfg['max_dates_per_year']} dates, clouds screened, then segmented with the U-Net. Banks = outer
edges of the main channel across the river axis (smoothed over {cfg['bank_smooth_km']} km); erosion = mainland that entered the
river corridor. Right / left bank as seen looking downstream.

{chr(10).join(blocks)}

## Erosion hotspots (first → last usable year, {cfg['reach_km']:g} km reaches)
![reaches](figures/reaches.png)

{_t(top[[c for c in ('river', 'km_from', 'km_to', 'eroded_right_km2', 'eroded_left_km2', 'max_right_retreat_m', 'max_left_retreat_m') if c in top.columns]]) if len(top) else '–'}

![areas](figures/areas.png)

---
Runtime {s['runtime_min']} min. Limits: optical imagery only (clouds/haze can hide water; dry season only),
{cfg['resolution']} m pixels (changes below ~2 pixels are noise), the corridor includes chars, and erosion of
char land inside the corridor is not counted as bank erosion.
"""
    (rep / "REPORT.md").write_text(md, encoding="utf-8")
    return md
