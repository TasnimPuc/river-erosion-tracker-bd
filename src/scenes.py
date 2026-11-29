"""Sentinel-2 L1C scenes for each river and year: search (BigQuery index, GCS listing for newer dates),
choose dry-season dates, download only the needed bands and build a cloud-screened 20 m composite on a
fixed UTM grid. Every composite is cached (GeoTIFF, local + bucket), so a stopped run resumes per river-year."""
from __future__ import annotations

import logging
import re
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)
BAND_RES = {"B02": 10, "B03": 10, "B04": 10, "B08": 10, "B11": 20, "B12": 20}


# ------------------------------------------------------------------ grid
def grid(bbox, epsg, res):
    """lon/lat bbox -> (transform, crs, (H, W)) on a res-metre UTM grid."""
    from rasterio.crs import CRS
    from rasterio.transform import from_origin
    from rasterio.warp import transform_bounds
    crs = CRS.from_epsg(epsg)
    l, b, r, t = transform_bounds("EPSG:4326", crs, *bbox, densify_pts=21)
    l, b, r, t = np.floor(l / res) * res, np.floor(b / res) * res, np.ceil(r / res) * res, np.ceil(t / res) * res
    return from_origin(l, t, res, res), crs, (int(round((t - b) / res)), int(round((r - l) / res)))


# ------------------------------------------------------------------ search
def search_bigquery(cfg, client, bbox, years) -> pd.DataFrame:
    from .gcp import query_df
    w, s, e, n = bbox
    months = ",".join(str(m) for m in cfg.months)
    sql = f"""
    SELECT granule_id, product_id, mgrs_tile,
           FORMAT_TIMESTAMP('%Y-%m-%dT%H:%M:%S', SAFE_CAST(sensing_time AS TIMESTAMP)) AS sensing_time,
           cloud_cover, base_url, total_size,
           FORMAT_TIMESTAMP('%Y%m%dT%H%M%S', SAFE_CAST(generation_time AS TIMESTAMP)) AS generation_time
    FROM `{cfg.s2_index}`
    WHERE north_lat > {s} AND south_lat < {n} AND west_lon < {e} AND east_lon > {w}
      AND EXTRACT(MONTH FROM SAFE_CAST(sensing_time AS TIMESTAMP)) IN ({months})
      AND EXTRACT(YEAR FROM SAFE_CAST(sensing_time AS TIMESTAMP)) BETWEEN {min(years)} AND {max(years)}
      AND cloud_cover <= {cfg.max_cloud}
    """
    df = query_df(client, sql)
    df["source"] = "bigquery"
    return df


def _parse_safe(name):
    m = re.search(r"(S2[ABC])_MSIL1C_(\d{8})T(\d{6})_N(\d{4})_R(\d{3})_T(\w{5})_(\d{8}T\d{6})", name)
    if not m:
        return None
    return dict(product_id=m.group(0), sensing_time=pd.Timestamp(m.group(2) + "T" + m.group(3)).isoformat(),
                mgrs_tile=m.group(6), baseline=int(m.group(4)), generation_time=m.group(7))


def search_gcs(cfg, gcs, tiles, years) -> pd.DataFrame:
    """Listing-based search (used for dates after the BigQuery index stops being updated)."""
    b = gcs.bucket(cfg.s2_bucket)
    rows = []
    for tile in tiles:
        zone, band, sq = tile[:2], tile[2], tile[3:]
        for y in years:
            for sat in ("S2A", "S2B", "S2C"):
                it = gcs.list_blobs(b, prefix=f"tiles/{zone}/{band}/{sq}/{sat}_MSIL1C_{y}", delimiter="/")
                list(it)                                                   # consume to fill prefixes
                for p in it.prefixes:
                    info = _parse_safe(p)
                    if info and pd.Timestamp(info["sensing_time"]).month in cfg.months:
                        rows.append(dict(info, base_url=f"gs://{cfg.s2_bucket}/{p.rstrip('/')}", source="gcs"))
    df = pd.DataFrame(rows)
    if not len(df):
        return df
    clouds = []
    for u in df.base_url:                                                  # tile cloud % from product metadata
        try:
            xml = b.blob(u.split(f"{cfg.s2_bucket}/", 1)[1] + "/MTD_MSIL1C.xml").download_as_bytes()
            v = ET.fromstring(xml).find(".//Cloud_Coverage_Assessment")
            clouds.append(float(v.text) if v is not None else np.nan)
        except Exception:
            clouds.append(np.nan)
    df["cloud_cover"] = clouds
    return df[df.cloud_cover.fillna(100) <= cfg.max_cloud].reset_index(drop=True)


def baseline(product_id: str) -> int:
    m = re.search(r"_N(\d{4})_", str(product_id))
    return int(m.group(1)) if m else 0


def tidy(df: pd.DataFrame, cfg) -> pd.DataFrame:
    """One granule per (tile, date) (latest processing), with date, year, day-of-year and score."""
    if not len(df):
        return df
    df = df.copy()
    t = pd.to_datetime(df.sensing_time, utc=True, format="mixed", errors="coerce")
    df["date"], df["year"], df["doy"] = t.dt.date.astype(str), t.dt.year, t.dt.dayofyear
    df["baseline"] = df.product_id.map(baseline)
    df["generation_time"] = df.generation_time.astype(str)
    df = df.sort_values("generation_time").drop_duplicates(["mgrs_tile", "date"], keep="last")
    return df.dropna(subset=["year"]).reset_index(drop=True)


def plan(df: pd.DataFrame, cfg) -> pd.DataFrame:
    """Rank dates per year: mean tile cloud + distance to the target day. The best date is the base, others fill gaps."""
    if not len(df):
        return df
    d = df.groupby(["year", "date"]).agg(tiles=("mgrs_tile", "nunique"), cloud=("cloud_cover", "mean"),
                                         doy=("doy", "first")).reset_index()
    d["score"] = d.cloud + 0.3 * (d.doy - cfg.target_doy).abs() - 5 * d.tiles      # whole-river coverage first
    d["rank"] = d.groupby("year").score.rank(method="first").astype(int)
    return d[d["rank"] <= cfg.max_dates_per_year].sort_values(["year", "rank"]).reset_index(drop=True)


# ------------------------------------------------------------------ reading
def band_blobs(gcs, cfg, base_url, bands) -> dict:
    b = gcs.bucket(cfg.s2_bucket)
    prefix = base_url.split(f"{cfg.s2_bucket}/", 1)[1].rstrip("/") + "/GRANULE/"
    found = {}
    for bl in gcs.list_blobs(b, prefix=prefix):
        for band in bands:
            if bl.name.endswith(f"_{band}.jp2") and "IMG_DATA" in bl.name:
                found[band] = bl
    return found


def read_band(path, band, dst_transform, dst_crs, dst_shape, res, offset):
    """One band file -> reflectance on the target grid (nan = no data)."""
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.warp import reproject, transform_bounds
    from rasterio.windows import from_bounds
    H, W = dst_shape
    l, t = dst_transform.c, dst_transform.f
    with rasterio.open(path) as src:
        bnd = transform_bounds(dst_crs, src.crs, l, t - H * res, l + W * res, t, densify_pts=21)
        win = from_bounds(*bnd, transform=src.transform).round_offsets().round_lengths()
        win = win.intersection(rasterio.windows.Window(0, 0, src.width, src.height))
        f = max(1, int(round(res / src.res[0])))
        shape = (max(1, int(win.height // f)), max(1, int(win.width // f)))
        a = src.read(1, window=win, out_shape=shape, resampling=Resampling.average).astype(np.float32)
        tr = src.window_transform(win) * rasterio.Affine.scale(win.width / shape[1], win.height / shape[0])
        src_crs = src.crs
    a = np.where(a > 0, np.maximum(a - offset, 1) / 10000.0, np.nan).astype(np.float32)
    out = np.full(dst_shape, np.nan, np.float32)
    reproject(a, out, src_transform=tr, src_crs=src_crs, dst_transform=dst_transform, dst_crs=dst_crs,
              resampling=Resampling.bilinear, src_nodata=np.nan, dst_nodata=np.nan)
    return out


def cloud_mask(x, bands):
    """Bright, not reddish (sand/chars are redder than clouds) or very bright in blue -> cloud."""
    b2, b4 = x[bands.index("B02")], x[bands.index("B04")]
    b11 = x[bands.index("B11")]
    return ((b2 > 0.22) & (b2 >= 0.95 * b4) & (b11 > 0.15)) | (b2 > 0.35)


def composite(cfg, source, granules: pd.DataFrame, dates: pd.DataFrame, dst, tmp: Path):
    """Fill the target grid date by date (best first) with cloud-free pixels. -> (x [C,H,W] float32, used, info)."""
    transform, crs, shape = dst
    C = len(cfg.bands)
    x = np.full((C,) + shape, np.nan, np.float32)
    used = np.zeros(shape, np.int8)
    info = []
    for _, d in dates.iterrows():
        if float(np.isfinite(x[0]).mean()) >= 0.999:
            break
        day = np.full((C,) + shape, np.nan, np.float32)
        for _, g in granules[granules.date == d.date].iterrows():
            gdir = tmp / str(g.product_id)
            try:
                files = source.fetch(g, gdir)
            except Exception as e:
                log.warning("skip granule %s (%s: %s)", g.product_id, type(e).__name__, str(e)[:150])
                continue
            off = 1000 if g.baseline >= 400 else 0                       # L1C radiometric offset since 2022-01-25
            arr = np.stack([read_band(files[b], b, transform, crs, shape, cfg.resolution, off) for b in cfg.bands])
            take = np.isnan(day[0]) & np.isfinite(arr).all(0)
            day[:, take] = arr[:, take]
            if source.cleanup:
                shutil.rmtree(gdir, ignore_errors=True)
        ok = np.isfinite(day).all(0)
        cl = ok & cloud_mask(np.nan_to_num(day), list(cfg.bands))
        take = np.isnan(x[0]) & ok & ~cl
        x[:, take] = day[:, take]
        used[take] = int(d["rank"])
        info.append(dict(date=d.date, rank=int(d["rank"]), tiles=int(d.tiles), cloud_index=float(d.cloud),
                         cloud_pixels=float(cl.sum() / max(ok.sum(), 1)), added=float(take.mean())))
    return x, used, info


class GcpSource:
    """BigQuery index (up to its last update) + GCS listing for later years; bands from gs://gcp-public-data-sentinel-2."""
    cleanup = True

    def __init__(self, cfg, project_id):
        from .gcp import bq_client, public_gcs
        self.cfg, self.project_id = cfg, project_id
        self.gcs = public_gcs(project_id)
        self.bq = bq_client(project_id) if cfg.scene_source == "bigquery" else None

    def search(self, bbox, years, tiles_hint=()) -> pd.DataFrame:
        cfg = self.cfg
        parts = []
        if self.bq is not None:
            parts.append(search_bigquery(cfg, self.bq, bbox, years))
        df = tidy(pd.concat(parts, ignore_index=True), cfg) if parts and len(parts[0]) else pd.DataFrame()
        have = set(df.year) if len(df) else set()
        tiles = sorted(set(df.mgrs_tile) if len(df) else set(tiles_hint))
        last = max(have) if have else min(years) - 1
        missing = [y for y in years if y > last or (not have)]
        if missing and tiles:
            log.info("GCS listing for years %s (tiles %s)", missing, tiles)
            g = search_gcs(cfg, self.gcs, tiles, missing)
            if len(g):
                g = g[[c for c in g.columns if c != "baseline"]]
                df = tidy(pd.concat([df, g], ignore_index=True), cfg) if len(df) else tidy(g, cfg)
        return df

    def fetch(self, g, gdir: Path) -> dict:
        blobs = band_blobs(self.gcs, self.cfg, g.base_url, self.cfg.bands)
        if len(blobs) < len(self.cfg.bands):
            raise FileNotFoundError(f"bands missing: {set(self.cfg.bands) - set(blobs)}")
        gdir.mkdir(parents=True, exist_ok=True)
        from concurrent.futures import ThreadPoolExecutor

        def get(item):
            band, bl = item
            f = gdir / f"{band}.jp2"
            if not f.exists():
                tmp = gdir / f"{band}.part"
                bl.download_to_filename(str(tmp))
                tmp.replace(f)
            return band, f
        with ThreadPoolExecutor(len(blobs)) as ex:
            return dict(ex.map(get, blobs.items()))


class LocalSource:
    """Same interface on a folder of band rasters + a scene table (tests / offline runs)."""
    cleanup = False

    def __init__(self, cfg, table: pd.DataFrame, root: Path):
        self.cfg, self.table, self.root = cfg, table, Path(root)

    def search(self, bbox, years, tiles_hint=()):
        w, s, e, n = bbox
        t = self.table
        t = t[(t.north_lat > s) & (t.south_lat < n) & (t.west_lon < e) & (t.east_lon > w)]
        return tidy(t, self.cfg)

    def fetch(self, g, gdir):
        return {b: next((self.root / g.product_id).glob(f"*_{b}.*")) for b in self.cfg.bands}


def save_tif(path, arr, transform, crs, nodata=0, dtype="uint16"):
    import rasterio
    arr = arr if arr.ndim == 3 else arr[None]
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", driver="GTiff", height=arr.shape[1], width=arr.shape[2], count=arr.shape[0],
                       dtype=dtype, crs=crs, transform=transform, nodata=nodata, compress="deflate", tiled=True,
                       predictor=2) as dst:
        dst.write(arr.astype(dtype))


def load_tif(path):
    import rasterio
    with rasterio.open(path) as src:
        return src.read(), src.transform, src.crs


def to_dn(x):
    return np.where(np.isfinite(x), np.clip(np.nan_to_num(x) * 10000, 1, 65535), 0).astype(np.uint16)


def from_dn(a):
    return np.where(a > 0, a.astype(np.float32) / 10000.0, np.nan).astype(np.float32)
