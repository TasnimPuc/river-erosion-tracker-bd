# Padma & Jamuna River Erosion Tracker — Sentinel-2 + U-Net 🌊🛰️

![repo health](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/TasnimPuc/river-erosion-tracker-bd/main/.github/health/badge.json)

How much land did the Padma and the Jamuna take, year by year? This project maps surface water in every dry season
since 2016 from Sentinel-2, finds the river banks and measures **bank erosion and accretion by bank and by 5 km
reach**. The project reports more than a pretty map:

- **A water model that is tested.** U-Net trained on **all** Sen1Floods11 hand-labelled Sentinel-2 chips (official
  train split; valid for early stopping; test split + the unseen Bolivia event held out) and compared with the
  classic MNDWI water index (fixed threshold and per-chip Otsu).
- **Scene search in BigQuery.** The public Sentinel-2 index (`bigquery-public-data.cloud_storage_geo_index`) finds
  dry-season L1C granules over each reach; years after the index's last update are found by listing the public
  bucket. Only the 6 needed bands are downloaded, read at 20 m, and the L1C radiometric offset (baseline ≥ 04.00)
  is removed.
- **Comparable years.** One composite per year: the best date (low cloud, close to late February) first, gaps and
  clouds filled from up to two more dates; composites with too little valid river area are reported but not used.
- **Banks, not just water.** Main channel → banks across a fixed river axis (left/right as seen downstream) →
  erosion = mainland that became river corridor. Chars inside the corridor are counted separately.
- **Resumable.** U-Net checkpoints every epoch; every river-year water map is cached in your GCS bucket, so a
  stopped Kaggle session skips finished years.

## Run on Kaggle (~1–1.5 h on one T4, mostly band downloads)
1. Import `notebooks/kaggle_run.ipynb`. Set GPU T4 and Internet On.
2. Add-ons → Google Cloud Services → attach your account, tick **BigQuery** and **Cloud Storage**, keep
   `project_id` (BigQuery billing project; the private bucket is created on first use). The config cell prints an
   access check.
3. Optional: add the `HF_TOKEN` secret and set `HF_USER` to publish the model and the Streamlit Space.
4. Run All. Download `results_for_github.zip` and unzip it here as `results/`. The water-probability GeoTIFFs are
   in `water_maps_geotiff.zip` and in the bucket (`maps/water/`).

## Streamlit demo
```bash
pip install -r requirements.txt
RESULTS_DIR=results MODEL_ID=HF_USER/sentinel2-water-unet streamlit run app/streamlit_app.py
```
Tab 1: year slider with the dry-season image, erosion map and reach hotspots. Tab 2: upload your own 6-band
Sentinel-2 GeoTIFF (B02, B03, B04, B08, B11, B12) and get the water mask.

## Model files
- `s2_water_unet.pth`: U-Net weights + encoder name, band order, normalisation, threshold; load with
  `src.model.load_model`. Input = L1C TOA reflectance (DN / 10000, offset removed) at 20 m.

## Results
See **[results/REPORT.md](results/REPORT.md)**: segmentation metrics, erosion map per river, yearly tables,
hotspot reaches.

## Local / CI
```bash
python -m pytest -q             # synthetic chips + synthetic Sentinel-2 granules: loading, training + resume, erosion geometry, report
python tools/build_notebook.py  # regenerate the Kaggle notebook after editing the code
```
CI install line: `pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu && pip install segmentation-models-pytorch rasterio scikit-image scipy pandas matplotlib pillow pytest ipython nbformat`

Study reaches (`src/config.py`): Jamuna from Bahadurabad to Aricha, Padma from Goalundo past Mawa to Chandpur.

## Data & licences
- Sentinel-2: Copernicus Sentinel data (ESA), free and open; Google Cloud public dataset + BigQuery index.
- Sen1Floods11: Bonafilia et al., *CVPRW 2020* (github.com/cloudtostreet/Sen1Floods11).

**Limitation:** optical imagery only (clouds, haze and shadows can hide water; dry season only), 20 m pixels
(changes smaller than ~2 pixels are noise), and the water model was trained mostly on flood scenes. Use the numbers
as estimates, not as a land-survey.
