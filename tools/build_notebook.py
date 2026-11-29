"""Builds notebooks/kaggle_run.ipynb from the repo (self-contained). Run: python tools/build_notebook.py"""
from pathlib import Path

import sys

import nbformat as nbf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nbsteps import cells as step_cells  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

INTRO = """# Padma & Jamuna River Erosion Tracker — Sentinel-2 + U-Net (Kaggle)

**Before Run All:** GPU **T4** · Internet **On** · Add-ons → Google Cloud Services → attach your account and tick
**BigQuery** and **Cloud Storage** (scene search in the public Sentinel-2 index + checkpoint/map cache).
Optional: secret `HF_TOKEN` to publish the model and a Streamlit Space.

Pipeline (~1–1.5 h on a T4, mostly downloading Sentinel-2 bands): Sen1Floods11 (all 446 hand-labelled chips) →
U-Net (checkpoint every epoch → bucket) → test + Bolivia evaluation vs MNDWI → BigQuery scene search → one
cloud-screened dry-season composite per river and year 2016–2026 → water maps (each river-year cached in the
bucket, so a restart skips finished years) → bank erosion by bank and 5 km reach → `s2_water_unet.pth` + report."""

INSTALL = """!pip install -q segmentation-models-pytorch rasterio scikit-image google-cloud-bigquery google-cloud-storage db-dtypes "huggingface_hub>=1.3,<2.0" 2>&1 | tail -1
import importlib.metadata as md, torch
print({p: md.version(p) for p in ("torch", "segmentation-models-pytorch", "rasterio", "google-cloud-bigquery")},
      "| GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none")"""

CONFIG = """import sys
sys.path.insert(0, "/kaggle/working/repo")
from src.config import Config

HF_USER = "YOUR_HF_USERNAME"          # <-- set to publish model + demo (needs HF_TOKEN secret)
publish = HF_USER != "YOUR_HF_USERNAME"
cfg = Config(
    work_dir="/kaggle/working/river",
    project_id="mimic-cxr-training",   # BigQuery billing project + GCS bucket (created if missing)
    years=tuple(range(2016, 2027)), epochs=60,
    hub_model_repo=f"{HF_USER}/sentinel2-water-unet" if publish else "",
    hub_space_repo=f"{HF_USER}/bd-river-erosion" if publish else "",
)
from src.gcp import check_access
check_access(cfg.project_id, ("bigquery", "gcs"))"""

SHOW = """import re, shutil, glob
from IPython.display import Markdown, Image, display
rep = f"{cfg.work_dir}/report"
md = open(f"{rep}/REPORT.md", encoding="utf-8").read()
display(Markdown(re.sub(r"!\\[.*?\\]\\(figures/.*?\\)", "", md)))
for f in sorted(glob.glob(f"{rep}/figures/*.png")):
    display(Image(filename=f))
shutil.make_archive("/kaggle/working/results_for_github", "zip", rep)
shutil.make_archive("/kaggle/working/water_maps_geotiff", "zip", f"{cfg.work_dir}/water")
print("Results zip  : /kaggle/working/results_for_github.zip -> unzip into the repo as results/")
print("Water maps   : /kaggle/working/water_maps_geotiff.zip (uint8 probability x200, 255 = no data; also in the bucket)")
print("Model (.pth) :", f"{cfg.work_dir}/model/s2_water_unet.pth")"""


def main():
    nb = nbf.v4.new_notebook()
    cells = [nbf.v4.new_markdown_cell(INTRO), nbf.v4.new_markdown_cell("## 1 · Setup"), nbf.v4.new_code_cell(INSTALL),
             nbf.v4.new_markdown_cell("## 2 · Project code\nThese cells write the package to `/kaggle/working/repo`. "
                                      "No need to edit them; the steps further down call this code."),
             nbf.v4.new_code_cell("!mkdir -p /kaggle/working/repo/src /kaggle/working/repo/app /kaggle/working/repo/space")]
    files = sorted((ROOT / "src").glob("*.py")) + sorted((ROOT / "app").glob("*.py")) + sorted((ROOT / "space").glob("*"))
    for f in files:
        rel = f.relative_to(ROOT).as_posix()
        cells.append(nbf.v4.new_code_cell(f"%%writefile /kaggle/working/repo/{rel}\n" + f.read_text(encoding="utf-8")))
    cells += [nbf.v4.new_markdown_cell("## 3 · Config\nChange only this cell."), nbf.v4.new_code_cell(CONFIG)]
    steps, n = step_cells(ROOT / "src" / "pipeline.py", 4)
    cells += steps + [nbf.v4.new_markdown_cell(f"## {n} · Results report\nAggregate results only (safe for GitHub)."),
                      nbf.v4.new_code_cell(SHOW)]
    nb["cells"] = cells
    nb["metadata"] = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                      "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True, "isGpuEnabled": True}}
    nbf.write(nb, ROOT / "notebooks" / "kaggle_run.ipynb")
    print("wrote notebooks/kaggle_run.ipynb")


if __name__ == "__main__":
    main()
