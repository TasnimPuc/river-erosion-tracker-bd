from __future__ import annotations

from dataclasses import asdict, dataclass, field

# River reaches (lon/lat boxes). Jamuna: Bahadurabad -> just above the Aricha confluence.
# Padma: Rajbari/Goalundo -> Mawa -> Chandpur (Meghna confluence).
RIVERS = {
    "jamuna": {"bbox": (89.45, 23.95, 89.98, 25.25), "epsg": 32645, "name": "Jamuna (Brahmaputra)"},
    "padma": {"bbox": (89.62, 23.18, 90.68, 23.88), "epsg": 32646, "name": "Padma (Ganges)"},
}


@dataclass
class Config:
    # --- training data: Sen1Floods11 hand-labelled Sentinel-2 chips (all 446: train/valid/test/Bolivia) ---
    sen1floods_bucket: str = "sen1floods11"
    sen1floods_prefix: str = "v1.1"
    sen1floods_hf: str = "blumenstiel/Sen1Floods11"   # fallback mirror (tar.gz) if GCS is not reachable
    local_dirs: list = field(default_factory=lambda: ["/kaggle/input"])  # a Kaggle copy is used if attached
    bands: tuple = ("B02", "B03", "B04", "B08", "B11", "B12")
    resolution: int = 20                  # metres; chips are averaged 2x2 (10 m -> 20 m) to match the maps
    seed: int = 42

    # --- U-Net water segmentation ---
    encoder: str = "resnet34"
    encoder_weights: str = "imagenet"     # "" for random init (tests / offline)
    epochs: int = 60
    lr: float = 1e-3
    batch_size: int = 16
    crop: int = 192                       # random crops of the 256x256 (20 m) chips
    ckpt_every: int = 1                   # epochs between bucket checkpoints

    # --- Sentinel-2 scenes for the rivers (BigQuery index + public GCS bucket) ---
    rivers: dict = field(default_factory=lambda: {k: dict(v) for k, v in RIVERS.items()})
    years: tuple = tuple(range(2016, 2027))
    months: tuple = (1, 2, 3, 4)          # dry season: low water, few clouds
    target_doy: int = 55                  # prefer late February for comparable water levels
    max_cloud: float = 20.0
    max_dates_per_year: int = 3           # extra dates only fill cloud / no-data gaps
    s2_bucket: str = "gcp-public-data-sentinel-2"
    s2_index: str = "bigquery-public-data.cloud_storage_geo_index.sentinel_2_index"
    scene_source: str = "bigquery"        # bigquery | gcs (listing only)

    # --- change analysis ---
    water_threshold: float = 0.5
    min_valid: float = 0.97               # composites with less valid area are reported but not used for change
    reach_km: float = 5.0
    bank_smooth_km: float = 1.0

    # --- outputs ---
    work_dir: str = "/kaggle/working/river"
    project_id: str = ""                  # BigQuery billing project + GCS checkpoints
    bucket: str = ""
    bucket_location: str = "US"
    gcs_prefix: str = "river-erosion"
    run_name: str = "main"
    local_store: str = ""
    hub_model_repo: str = ""              # e.g. "your-hf-user/sentinel2-water-unet" (needs HF_TOKEN secret)
    hub_space_repo: str = ""              # e.g. "your-hf-user/bd-river-erosion"   (Streamlit, Docker Space)
    hf_token_secret: str = "HF_TOKEN"

    def to_dict(self):
        return asdict(self)
