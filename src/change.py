"""From yearly water masks to bank erosion.

1. main channel = largest connected water body (after a small opening that cuts thin links to ponds/canals);
2. a fixed river axis per reach (PCA of the main channel over all years): u = distance downstream, v = across;
3. per 20 m slice along u, the banks are the outermost main-channel pixels (median-smoothed over ~1 km), and the
   river corridor (water + chars between the banks) is everything in between;
4. bank erosion = land that entered the corridor (t0 -> t1), accretion = corridor that became mainland.
Right / left bank are as seen looking downstream."""
from __future__ import annotations

import numpy as np
import pandas as pd


def main_channel(water: np.ndarray, valid: np.ndarray, open_px: int = 1, close_px: int = 4):
    from scipy import ndimage as ndi
    w = water & valid
    if open_px:
        w = ndi.binary_opening(w, structure=_disk(open_px))
    lab, n = ndi.label(w)
    if n == 0:
        return np.zeros_like(w)
    sizes = ndi.sum(w, lab, index=np.arange(1, n + 1))
    m = lab == (1 + int(np.argmax(sizes)))
    if close_px:
        m = ndi.binary_closing(m, structure=_disk(close_px)) | m
    return m


def _disk(r):
    y, x = np.ogrid[-r:r + 1, -r:r + 1]
    return x * x + y * y <= r * r


class Axis:
    """Downstream axis fitted to the river pixels (image coords, row down)."""

    def __init__(self, mask: np.ndarray, sample: int = 200_000, seed: int = 0):
        rr, cc = np.nonzero(mask)
        if len(rr) > sample:
            i = np.random.default_rng(seed).choice(len(rr), sample, replace=False)
            rr, cc = rr[i], cc[i]
        pts = np.stack([cc, rr], 1).astype(np.float64)
        self.o = pts.mean(0)
        _, _, vt = np.linalg.svd(pts - self.o, full_matrices=False)
        u = vt[0]
        if u[1] < 0:                                   # downstream = increasing row (rivers flow south here)
            u = -u
        self.u = u                                     # (dc, dr)
        self.v = np.array([-u[1], u[0]])               # right of the flow direction (image coords)
        uv = (pts - self.o) @ np.stack([self.u, self.v], 1)
        self.umin, self.umax = np.floor(uv[:, 0].min()) - 50, np.ceil(uv[:, 0].max()) + 50

    def coords(self, shape):
        H, W = shape
        cc, rr = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
        dc, dr = cc - self.o[0], rr - self.o[1]
        return dc * self.u[0] + dr * self.u[1], dc * self.v[0] + dr * self.v[1]


def banks(channel: np.ndarray, U, V, axis: Axis, smooth_px: int):
    """Per 1-pixel slice along the axis: left (min v) and right (max v) bank of the main channel."""
    from scipy.ndimage import median_filter
    nb = int(axis.umax - axis.umin) + 1
    b = np.clip((U[channel] - axis.umin).astype(np.int64), 0, nb - 1)
    v = V[channel]
    left = np.full(nb, np.inf)
    right = np.full(nb, -np.inf)
    np.minimum.at(left, b, v)
    np.maximum.at(right, b, v)
    ok = np.isfinite(left) & np.isfinite(right)
    left[~ok], right[~ok] = np.nan, np.nan
    if smooth_px > 1 and ok.sum() > smooth_px:
        idx = np.flatnonzero(ok)
        left[idx] = median_filter(left[idx], size=smooth_px, mode="nearest")
        right[idx] = median_filter(right[idx], size=smooth_px, mode="nearest")
    return left, right


def corridor(U, V, axis: Axis, left, right):
    nb = len(left)
    b = np.clip((U - axis.umin).astype(np.int64), 0, nb - 1)
    lo, hi = left[b], right[b]
    return np.isfinite(lo) & (V >= lo) & (V <= hi)


def analyse(water_by_year: dict, valid_by_year: dict, px_m: float, cfg):
    """-> per-year table, per-pair erosion table, per-reach table, corridors, axis."""
    years = sorted(water_by_year)
    channels = {y: main_channel(water_by_year[y], valid_by_year[y]) for y in years}
    union = np.zeros_like(next(iter(channels.values())))
    for y in years:
        union |= channels[y]
    axis = Axis(union)
    U, V = axis.coords(union.shape)
    smooth = max(1, int(cfg.bank_smooth_km * 1000 / px_m)) | 1
    km2 = (px_m / 1000) ** 2
    cor, bk, rows = {}, {}, []
    for y in years:
        l, r = banks(channels[y], U, V, axis, smooth)
        cor[y], bk[y] = corridor(U, V, axis, l, r), (l, r)
        w = water_by_year[y] & valid_by_year[y]
        width = (r - l) * px_m / 1000
        rows.append(dict(year=y, valid_frac=float(valid_by_year[y][union].mean()) if union.any() else 0.0,
                         water_km2=float(w.sum() * km2), main_channel_km2=float(channels[y].sum() * km2),
                         corridor_km2=float(cor[y].sum() * km2), char_land_km2=float((cor[y] & ~w).sum() * km2),
                         mean_width_km=float(np.nanmean(width)) if np.isfinite(width).any() else np.nan))
    yearly = pd.DataFrame(rows)
    good = [y for y in years if yearly.set_index("year").valid_frac[y] >= cfg.min_valid]
    pairs, reach_rows = [], []
    right_side = V > 0
    for y0, y1 in zip(good[:-1], good[1:]):
        pairs.append(_pair(cor, bk, y0, y1, U, V, axis, km2, px_m))
    if len(good) >= 2:
        pairs.append(dict(_pair(cor, bk, good[0], good[-1], U, V, axis, km2, px_m), span="first→last"))
        reach_rows = _reaches(cor, bk, good[0], good[-1], U, V, axis, km2, px_m, cfg.reach_km)
    return yearly, pd.DataFrame(pairs), pd.DataFrame(reach_rows), cor, axis, good, (U, V, right_side)


def _side(cor0, l0, r0, U, V, axis):
    nb = len(l0)
    b = np.clip((U - axis.umin).astype(np.int64), 0, nb - 1)
    mid = (l0[b] + r0[b]) / 2
    mid = np.where(np.isfinite(mid), mid, 0)
    return V > mid                                    # True = right bank side


def _pair(cor, bk, y0, y1, U, V, axis, km2, px_m):
    c0, c1 = cor[y0], cor[y1]
    both = np.isfinite(bk[y0][0][np.clip((U - axis.umin).astype(np.int64), 0, len(bk[y0][0]) - 1)]) & \
           np.isfinite(bk[y1][0][np.clip((U - axis.umin).astype(np.int64), 0, len(bk[y1][0]) - 1)])
    right = _side(c0, *bk[y0], U, V, axis)
    ero, acc = c1 & ~c0 & both, c0 & ~c1 & both
    l0, r0 = bk[y0]
    l1, r1 = bk[y1]
    ok = np.isfinite(l0) & np.isfinite(l1)
    return dict(span="consecutive", year0=y0, year1=y1, years=y1 - y0,
                eroded_right_km2=float((ero & right).sum() * km2), eroded_left_km2=float((ero & ~right).sum() * km2),
                accreted_right_km2=float((acc & right).sum() * km2), accreted_left_km2=float((acc & ~right).sum() * km2),
                eroded_km2_per_year=float(ero.sum() * km2 / max(y1 - y0, 1)),
                mean_right_bank_shift_m=float(np.nanmean((r1 - r0)[ok]) * px_m) if ok.any() else np.nan,
                mean_left_bank_shift_m=float(np.nanmean((l0 - l1)[ok]) * px_m) if ok.any() else np.nan)


def _reaches(cor, bk, y0, y1, U, V, axis, km2, px_m, reach_km):
    c0, c1 = cor[y0], cor[y1]
    right = _side(c0, *bk[y0], U, V, axis)
    ero = c1 & ~c0
    step = reach_km * 1000 / px_m
    r_id = np.floor((U - axis.umin) / step).astype(np.int64)
    rows = []
    n = int(r_id.max()) + 1
    er = np.bincount(r_id[ero & right], minlength=n) * km2
    el = np.bincount(r_id[ero & ~right], minlength=n) * km2
    l0, r0 = bk[y0]
    l1, r1 = bk[y1]
    for k in range(n):
        s = slice(int(k * step), int((k + 1) * step))
        ok = np.isfinite(l0[s]) & np.isfinite(l1[s])
        if not ok.any():
            continue
        rows.append(dict(reach=k, km_from=round(k * reach_km, 1), km_to=round((k + 1) * reach_km, 1),
                         year0=y0, year1=y1, eroded_right_km2=float(er[k]), eroded_left_km2=float(el[k]),
                         max_right_retreat_m=float(np.nanmax((r1[s] - r0[s])[ok]) * px_m),
                         max_left_retreat_m=float(np.nanmax((l0[s] - l1[s])[ok]) * px_m)))
    return rows
