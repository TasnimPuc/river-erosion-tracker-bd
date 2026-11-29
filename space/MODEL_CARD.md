---
library_name: pytorch
tags: [remote-sensing, sentinel-2, water-segmentation, unet, river-erosion, bangladesh]
datasets: [sen1floods11]
license: mit
---
# Sentinel-2 water U-Net (20 m)

U-Net (`segmentation_models_pytorch`) trained on the Sen1Floods11 hand-labelled Sentinel-2 L1C chips
(Bonafilia et al., CVPRW 2020) to map surface water, used to track bank erosion of the Padma and Jamuna in Bangladesh.

- Input: 6 bands `B02, B03, B04, B08, B11, B12` as L1C TOA reflectance (DN / 10000; for processing baseline ≥ 04.00
  subtract the 1000 offset first) at 20 m. Normalisation is inside the model.
- Output: water logit per pixel; `sigmoid ≥ 0.5` = water.
- File: `s2_water_unet.pth` = `{"state_dict", "encoder", "bands", "mean", "std", ...}`; load with `src.model.load_model`.
- Metrics (test split and the unseen Bolivia event, vs MNDWI baselines): see `results/REPORT.md` in the GitHub repo.

Limits: optical only (clouds, haze, shadows), trained mostly on flood scenes.
