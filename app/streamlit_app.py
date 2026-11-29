"""Streamlit: browse the Padma / Jamuna erosion results and run the water U-Net on your own Sentinel-2 GeoTIFF.

    RESULTS_DIR=results MODEL_ID=your-hf-user/sentinel2-water-unet streamlit run app/streamlit_app.py
"""
import os
import sys
from pathlib import Path

for p in (Path(__file__).resolve().parent, Path(__file__).resolve().parents[1]):
    sys.path.insert(0, str(p))

import numpy as np
import pandas as pd
import streamlit as st

RES = Path(os.environ.get("RESULTS_DIR", "results"))
MODEL_ID = os.environ.get("MODEL_ID", "model/s2_water_unet.pth")
st.set_page_config(page_title="নদীভাঙন ট্র্যাকার", page_icon="🌊", layout="wide")
NAMES = {"jamuna": "যমুনা (Jamuna)", "padma": "পদ্মা (Padma)"}


@st.cache_resource
def model():
    from src.model import load_model
    path = MODEL_ID
    if not os.path.exists(path):
        from huggingface_hub import hf_hub_download
        path = hf_hub_download(MODEL_ID, "s2_water_unet.pth")
    return load_model(path, "cpu")


def csv(name):
    f = RES / name
    return pd.read_csv(f) if f.exists() else pd.DataFrame()


st.title("🌊 পদ্মা ও যমুনার পাড় ভাঙন — Sentinel-2 + U-Net")
tab1, tab2 = st.tabs(["বছরভিত্তিক ফলাফল", "নিজের Sentinel-2 ছবিতে পানি শনাক্ত"])

with tab1:
    yearly, pairs, reach = csv("yearly.csv"), csv("erosion_pairs.csv"), csv("reach_erosion.csv")
    if not len(yearly):
        st.warning(f"`{RES}/yearly.csv` পাওয়া যায়নি — Kaggle নোটবুক চালিয়ে results/ ফোল্ডার যোগ করো।")
    else:
        river = st.radio("নদী", sorted(yearly.river.unique()), format_func=lambda r: NAMES.get(r, r), horizontal=True)
        y = yearly[yearly.river == river]
        fl = pairs[(pairs.river == river) & (pairs.span == "first→last")]
        c1, c2, c3 = st.columns(3)
        if len(fl):
            x = fl.iloc[0]
            c1.metric(f"ভাঙা মূল ভূমি {int(x.year0)}→{int(x.year1)}", f"{x.eroded_right_km2 + x.eroded_left_km2:.1f} km²")
            c2.metric("ডান তীর / বাম তীর", f"{x.eroded_right_km2:.1f} / {x.eroded_left_km2:.1f} km²")
            c3.metric("নতুন জেগে ওঠা জমি", f"{x.accreted_right_km2 + x.accreted_left_km2:.1f} km²")
        years = sorted(int(v) for v in y.year)
        yr = st.select_slider("বছর", years, value=years[-1])
        a, b = st.columns(2)
        t = RES / "thumbs" / f"{river}_{yr}.png"
        if t.exists():
            a.image(str(t), caption=f"{yr} শুষ্ক মৌসুম (SWIR-NIR-Red: পানি গাঢ় নীল, চর উজ্জ্বল)", use_container_width=True)
        ch = RES / "figures" / f"change_{river}.png"
        if ch.exists():
            b.image(str(ch), caption="লাল = ভাঙা জমি, সবুজ = নতুন জমি", use_container_width=True)
        st.subheader("প্রতি বছর")
        st.dataframe(y, use_container_width=True, hide_index=True)
        r = reach[reach.river == river] if len(reach) else reach
        if len(r):
            st.subheader("কোন অংশে ভাঙন বেশি (৫ কিমি করে, উজান থেকে ভাটি)")
            st.bar_chart(r.set_index("km_from")[["eroded_right_km2", "eroded_left_km2"]])

with tab2:
    st.markdown("৬-ব্যান্ডের GeoTIFF দাও: **B02, B03, B04, B08, B11, B12** (Sentinel-2 L1C DN, ২০ মি. ভালো)। "
                "২০২২-এর পরের ছবিতে (baseline ≥ 04.00) DN থেকে ১০০০ বাদ দেওয়ার অপশন চালু রাখো।")
    up = st.file_uploader("GeoTIFF", type=["tif", "tiff"])
    off = st.checkbox("১০০০ offset বাদ দাও (baseline ≥ 04.00)", value=True)
    if up is not None:
        import rasterio
        from rasterio.io import MemoryFile

        from src.model import predict_tiles
        with MemoryFile(up.read()) as mf, mf.open() as src:
            a = src.read().astype(np.float32)
            px = abs(src.transform.a) if src.crs and src.crs.is_projected else None
        if a.shape[0] != 6:
            st.error(f"৬টি ব্যান্ড দরকার, পাওয়া গেছে {a.shape[0]}")
        else:
            x = np.where(a > 0, np.maximum(a - (1000 if off else 0), 1) / 10000, 0).astype(np.float32)
            m, ck = model()
            with st.spinner("U-Net চলছে..."):
                p = predict_tiles(m, x, tile=256, overlap=32, batch=4, device="cpu")
            w = p >= ck.get("threshold", 0.5)
            rgb = np.clip(np.stack([x[4], x[3], x[2]], -1) / 0.35, 0, 1)
            over = rgb.copy()
            over[w] = 0.4 * over[w] + 0.6 * np.array([0.1, 0.4, 1.0])
            c1, c2 = st.columns(2)
            c1.image(rgb, caption="SWIR-NIR-Red", use_container_width=True, clamp=True)
            c2.image(over, caption="নীল = পানি (U-Net)", use_container_width=True, clamp=True)
            if px:
                st.metric("পানির আয়তন", f"{w.sum() * (px / 1000) ** 2:.2f} km²")
st.caption("ডেটা: Copernicus Sentinel-2 (ESA), প্রশিক্ষণ: Sen1Floods11। এটি গবেষণা টুল — সরকারি জরিপের বিকল্প নয়।")
