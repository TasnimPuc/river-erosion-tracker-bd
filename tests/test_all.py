"""Synthetic Sen1Floods11 chips + synthetic Sentinel-2 granules (GeoTIFF band files in UTM 45N) for a small
fake river whose right bank retreats between years: loading, training + resume, composites, erosion, report."""
import numpy as np
import pandas as pd
import pytest

from src.config import Config

WATER = dict(B02=.06, B03=.07, B04=.05, B08=.03, B11=.01, B12=.005)
LAND = dict(B02=.08, B03=.10, B04=.09, B08=.30, B11=.25, B12=.15)
S2 = ["B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B10", "B11", "B12"]


def _tif(path, arr, transform, crs, dtype):
    import rasterio
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = arr if arr.ndim == 3 else arr[None]
    with rasterio.open(path, "w", driver="GTiff", height=arr.shape[1], width=arr.shape[2], count=arr.shape[0],
                       dtype=dtype, crs=crs, transform=transform) as d:
        d.write(arr.astype(dtype))


def _chips(root, n=24, size=128):
    from rasterio.transform import from_origin
    r = np.random.default_rng(0)
    hl = root / "v1.1" / "data" / "flood_events" / "HandLabeled"
    ids = [f"{'Bolivia' if i >= n - 3 else 'India'}_{1000 + i}" for i in range(n)]
    for c in ids:
        yy, xx = np.mgrid[:size, :size]
        water = (np.sin(xx / r.uniform(6, 14) + r.uniform(0, 6)) + 0.3 * np.cos(yy / 9)) > 0.4
        x = np.zeros((13, size, size), np.float32)
        for b in S2:
            v = np.where(water, WATER.get(b, .05), LAND.get(b, .2))
            x[S2.index(b)] = (v + r.normal(0, .01, v.shape)).clip(.001) * 10000
        lab = water.astype(np.int16)
        lab[:4] = -1
        tr = from_origin(0, 0, 10, 10)
        _tif(hl / "S2Hand" / f"{c}_S2Hand.tif", x, tr, "EPSG:32645", "uint16")
        _tif(hl / "LabelHand" / f"{c}_LabelHand.tif", lab, tr, "EPSG:32645", "int16")
    sp = root / "v1.1" / "splits" / "flood_handlabeled"
    sp.mkdir(parents=True)
    parts = {"train": ids[:12], "valid": ids[12:16], "test": ids[16:n - 3], "bolivia": ids[n - 3:]}
    from src.sen1floods import SPLIT_FILES
    for k, v in parts.items():
        pd.DataFrame({0: [f"{c}_S1Hand.tif" for c in v], 1: [f"{c}_LabelHand.tif" for c in v]}).to_csv(
            sp / SPLIT_FILES[k], header=False, index=False)
    return root


BBOX = (89.70, 24.00, 89.74, 24.06)          # ~4 x 6.6 km


def _scenes(root):
    """Two years; the river's right (west) bank retreats 15 px (300 m) along the whole reach."""
    from rasterio.transform import from_origin
    from rasterio.warp import transform_bounds
    l, b, r, t = transform_bounds("EPSG:4326", "EPSG:32645", 89.69, 23.99, 89.75, 24.07)
    rows = []
    for year, west_shift, baseline in ((2018, 0, "N0206"), (2023, 300, "N0509")):
        pid = f"S2B_MSIL1C_{year}0220T043839_{baseline}_R033_T45QYF_{year}0220T063104"
        for band, val in WATER.items():
            res = 10 if band in ("B02", "B03", "B04", "B08") else 20
            W, H = int((r - l) / res), int((t - b) / res)
            xs = l + (np.arange(W) + .5) * res
            cx = (l + r) / 2
            water = (xs > cx - 600 - west_shift) & (xs < cx + 600)
            water = np.broadcast_to(water, (H, W)).copy()
            water[:, :] &= ~((np.abs(xs - cx) < 150)[None, :] & (np.arange(H)[:, None] % 200 < 120))  # a char
            v = np.where(water, val, LAND[band]) * 10000 + (1000 if baseline >= "N0400" else 0)
            _tif(root / pid / f"T45QYF_{year}0220T043839_{band}.tif", v, from_origin(l, t, res, res), "EPSG:32645", "uint16")
        rows.append(dict(product_id=pid, mgrs_tile="45QYF", sensing_time=f"{year}-02-20T04:38:39",
                         cloud_cover=1.0, base_url=f"local/{pid}", generation_time=f"{year}0220T063104",
                         north_lat=24.07, south_lat=23.99, west_lon=89.69, east_lon=89.75))
    return pd.DataFrame(rows)


def _cfg(tmp, **kw):
    base = dict(work_dir=str(tmp / "o"), local_dirs=[str(tmp / "input")], encoder="resnet18", encoder_weights="",
                epochs=2, batch_size=4, crop=64, years=(2018, 2023), min_valid=0.9,
                rivers={"testriver": {"bbox": BBOX, "epsg": 32645, "name": "Test river"}},
                local_store=str(tmp / "bucket"))
    base.update(kw)
    return Config(**base)


def test_sen1floods_loading(tmp_path):
    from src import sen1floods
    _chips(tmp_path / "input")
    cfg = _cfg(tmp_path)
    X, Y, meta = sen1floods.load(cfg, tmp_path / "o")
    assert X.shape == (24, 6, 64, 64) and Y.shape == (24, 64, 64)
    assert set(meta.split) == {"train", "valid", "test", "bolivia"} and (Y[:, :2] == -1).all()
    assert 0.02 < float(X[:, 3].astype(np.float32).mean()) < 0.4                # reflectance scale (DN / 10000)
    assert (tmp_path / "o" / "data" / "sen1floods11_20m.npz").exists()


def test_erosion_geometry():
    """A straight N-S river whose right (west) bank moves 15 px: eroded right-bank area must match."""
    from src.change import analyse
    H, W = 400, 300
    w0 = np.zeros((H, W), bool); w0[:, 120:180] = True
    w1 = np.zeros((H, W), bool); w1[:, 105:180] = True
    w0[50:350, 145:155] = False                                                  # char inside the corridor
    valid = {y: np.ones((H, W), bool) for y in (2018, 2023)}
    cfg = Config(min_valid=0.9, bank_smooth_km=0.2, reach_km=2.0)
    yearly, pairs, reach, cor, axis, good, _ = analyse({2018: w0, 2023: w1}, valid, 20.0, cfg)
    p = pairs[pairs.span == "consecutive"].iloc[0]
    expect = H * 15 * 0.02 ** 2                                                  # km²
    assert abs(p.eroded_right_km2 - expect) / expect < 0.15 and p.eroded_left_km2 < 0.1 * expect
    assert abs(p.mean_right_bank_shift_m - 300) < 40
    assert yearly.char_land_km2.iloc[0] > 0                                       # char counted inside the corridor


def test_pipeline_and_resume(tmp_path):
    from src.pipeline import run
    from src.scenes import LocalSource
    from src.train import history
    _chips(tmp_path / "input")
    table = _scenes(tmp_path / "s2")
    cfg = _cfg(tmp_path)
    s = run(cfg, source=LocalSource(cfg, table, tmp_path / "s2"))
    assert {"U-Net", "MNDWI > 0", "MNDWI Otsu (per chip)"} <= {r["model"] for r in s["segmentation"]}
    o = tmp_path / "o"
    assert (o / "model" / "s2_water_unet.pth").exists() and (o / "report" / "REPORT.md").exists()
    comp = pd.read_csv(o / "tables" / "composites.csv")
    assert (comp.status == "ok").all()
    assert list((tmp_path / "bucket").rglob("last.pt")) and list((tmp_path / "bucket").rglob("testriver_2023.tif"))
    # new session, same bucket, one more epoch: epochs 1-2 come from the checkpoint, maps from the cache
    cfg2 = _cfg(tmp_path, work_dir=str(tmp_path / "o2"), epochs=3)
    run(cfg2, source=LocalSource(cfg2, table.iloc[:0], tmp_path / "s2"))      # empty table: maps must come from bucket
    h = history(tmp_path / "o2" / "ckpt")
    assert list(h.epoch) == [1, 2, 3] and list(h.source) == ["checkpoint", "checkpoint", "this session"]
    assert (pd.read_csv(tmp_path / "o2" / "tables" / "composites.csv").status == "ok").all()


def test_notebook_steps(tmp_path):
    import sys
    from pathlib import Path
    from src.scenes import LocalSource
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "tools"))
    from nbsteps import exec_steps
    _chips(tmp_path / "input")
    table = _scenes(tmp_path / "s2")
    cfg = _cfg(tmp_path, epochs=1)
    ns = exec_steps(root / "src" / "pipeline.py", cfg, source=LocalSource(cfg, table, tmp_path / "s2"))
    assert ns["result"]["composites"] == 2


def test_offset_and_scene_plan():
    from src.scenes import baseline, plan, tidy
    assert baseline("S2A_MSIL1C_20220210T043851_N0400_R033_T45QYF_x") == 400
    df = pd.DataFrame(dict(product_id=["a_N0206_", "b_N0206_", "c_N0509_"], mgrs_tile=["45QYF"] * 3,
                           sensing_time=["2019-02-20T04:00:00", "2019-04-25T04:00:00", "2023-02-01T04:00:00"],
                           cloud_cover=[2.0, 0.0, 5.0], base_url="x", generation_time=["1", "2", "3"]))
    p = plan(tidy(df, Config()), Config(max_dates_per_year=1))
    assert list(p.date) == ["2019-02-20", "2023-02-01"]                          # season beats 2 % cloud difference
