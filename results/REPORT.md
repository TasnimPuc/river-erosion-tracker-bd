# Results — Padma & Jamuna bank erosion from Sentinel-2

**Water model.** U-Net (resnet34 encoder) trained on all Sen1Floods11 hand-labelled Sentinel-2 chips of the
official train split (252 chips; valid 89, test 90,
Bolivia 15 held out), bands B02, B03, B04, B08, B11, B12 at 20 m. Best epoch 42.

| model | split | chips | iou | f1 | precision | recall | accuracy | pixels |
|---|---|---|---|---|---|---|---|---|
| U-Net | valid | 89 | 0.811 | 0.896 | 0.909 | 0.883 | 0.976 | 5081498 |
| MNDWI > 0 | valid | 89 | 0.616 | 0.762 | 0.632 | 0.960 | 0.931 | 5081498 |
| MNDWI Otsu (per chip) | valid | 89 | 0.344 | 0.512 | 0.355 | 0.915 | 0.800 | 5081498 |
| U-Net | test | 90 | 0.831 | 0.908 | 0.925 | 0.892 | 0.977 | 5123838 |
| MNDWI > 0 | test | 90 | 0.678 | 0.808 | 0.700 | 0.957 | 0.942 | 5123838 |
| MNDWI Otsu (per chip) | test | 90 | 0.379 | 0.550 | 0.399 | 0.883 | 0.815 | 5123838 |
| U-Net | bolivia | 15 | 0.796 | 0.887 | 0.891 | 0.882 | 0.963 | 720329 |
| MNDWI > 0 | bolivia | 15 | 0.569 | 0.725 | 0.580 | 0.968 | 0.880 | 720329 |
| MNDWI Otsu (per chip) | bolivia | 15 | 0.446 | 0.617 | 0.472 | 0.890 | 0.820 | 720329 |

![segmentation](figures/segmentation.png)

Held-out chips by country (test + Bolivia):

| country | chips | iou | f1 | precision | recall | accuracy | pixels |
|---|---|---|---|---|---|---|---|
| Bolivia | 15 | 0.796 | 0.887 | 0.891 | 0.882 | 0.963 | 720329 |
| Ghana | 11 | 0.566 | 0.723 | 0.889 | 0.609 | 0.962 | 534138 |
| India | 14 | 0.875 | 0.934 | 0.935 | 0.932 | 0.971 | 807966 |
| Mekong | 6 | 0.920 | 0.958 | 0.960 | 0.956 | 0.988 | 364041 |
| Nigeria | 4 | 0.932 | 0.965 | 0.964 | 0.965 | 0.988 | 190404 |
| Pakistan | 6 | 0.757 | 0.862 | 0.942 | 0.794 | 0.953 | 277547 |
| Paraguay | 14 | 0.712 | 0.831 | 0.814 | 0.850 | 0.979 | 814423 |
| Somalia | 6 | 0.816 | 0.899 | 0.894 | 0.903 | 0.986 | 333417 |
| Spain | 6 | 0.837 | 0.911 | 0.906 | 0.916 | 0.955 | 370569 |
| Sri-Lanka | 9 | 0.922 | 0.960 | 0.972 | 0.947 | 0.985 | 513862 |
| USA | 14 | 0.770 | 0.870 | 0.896 | 0.846 | 0.991 | 917471 |

**River maps.** For every year 2016–2026: the best dry-season (months 1, 2, 3, 4) Sentinel-2 L1C date
(tile cloud ≤ 20 %, closest to day 55) found via the BigQuery index (newer dates by listing the public
bucket), gaps filled from up to 3 dates, clouds screened, then segmented with the U-Net. Banks = outer
edges of the main channel across the river axis (smoothed over 1.0 km); erosion = mainland that entered the
river corridor. Right / left bank as seen looking downstream.

### Jamuna (Brahmaputra)
**2016→2019: 242.3 km² of mainland eroded** (right bank 154.8, left bank 87.5); 125.7 km² accreted.

![change](figures/change_jamuna.png)
![years](figures/years_jamuna.png)

Year by year (`used` = composite valid on ≥97% of the river area):

| year | dates | valid_frac | used | water_km2 | corridor_km2 | char_land_km2 | mean_width_km |
|---|---|---|---|---|---|---|---|
| 2016 | 2016-03-18, 2016-03-01, 2016-02-17 | 1.000 | True | 512.156 | 1398.199 | 987.487 | 9.589 |
| 2017 | 2017-02-11, 2017-02-24 | 1.000 | True | 2547.046 | 1326.959 | 877.340 | 9.091 |
| 2018 | 2018-02-21, 2018-03-03, 2018-02-16 | 0.940 | False | 2266.038 | 1433.760 | 917.637 | 9.845 |
| 2019 | 2019-03-03, 2019-03-08, 2019-02-24 | 1.000 | True | 828.048 | 1514.789 | 1067.692 | 10.387 |
| 2020 | 2020-02-21, 2020-02-11, 2020-03-02 | 0.872 | False | 2097.757 | 1316.562 | 860.965 | 9.053 |
| 2021 | 2021-02-25, 2021-02-15, 2021-03-02 | 0.954 | False | 1809.521 | 1308.398 | 821.140 | 8.988 |
| 2022 | 2022-03-02, 2022-02-15, 2022-03-07 | 0.953 | False | 1070.024 | 1320.300 | 830.723 | 9.071 |
| 2023 | 2023-02-20, 2023-03-02, 2023-02-15 | 0.939 | False | 2506.536 | 1878.255 | 1154.438 | 15.282 |
| 2024 | 2024-03-01, 2024-03-06, 2024-02-10 | 0.955 | False | 1067.096 | 1421.085 | 974.679 | 9.762 |
| 2025 |  | 0.000 | False | 0.000 | 0.000 | 0.000 | – |
| 2026 | 2026-02-14, 2026-03-06 | 0.948 | False | 1296.322 | 1542.280 | 1159.925 | 10.596 |

Bank erosion between consecutive usable years:

| span | year0 | year1 | eroded_right_km2 | eroded_left_km2 | accreted_right_km2 | accreted_left_km2 | mean_right_bank_shift_m | mean_left_bank_shift_m |
|---|---|---|---|---|---|---|---|---|
| consecutive | 2016 | 2017 | 141.675 | 57.115 | 198.126 | 72.022 | -699.773 | 209.610 |
| consecutive | 2017 | 2019 | 188.257 | 47.845 | 14.696 | 33.506 | 1192.193 | 97.120 |
| first→last | 2016 | 2019 | 154.798 | 87.482 | 64.057 | 61.644 | 492.593 | 307.094 |

### Padma (Ganges)
**2016→2026: 183.2 km² of mainland eroded** (right bank 171.7, left bank 11.5); 293.0 km² accreted.

![change](figures/change_padma.png)
![years](figures/years_padma.png)

Year by year (`used` = composite valid on ≥97% of the river area):

| year | dates | valid_frac | used | water_km2 | corridor_km2 | char_land_km2 | mean_width_km |
|---|---|---|---|---|---|---|---|
| 2016 | 2016-02-17 | 1.000 | True | 1213.083 | 3827.160 | 2972.125 | 29.688 |
| 2017 | 2017-02-11, 2017-02-01 | 0.998 | True | 1495.357 | 4097.782 | 3106.361 | 31.832 |
| 2018 | 2018-02-21 | 0.999 | True | 1303.457 | 3866.369 | 2981.142 | 29.969 |
| 2019 | 2019-03-03 | 1.000 | True | 970.212 | 3858.723 | 3109.050 | 29.904 |
| 2020 | 2020-02-21 | 0.999 | True | 1214.601 | 3919.576 | 3057.730 | 30.395 |
| 2021 | 2021-02-25, 2021-03-02 | 0.999 | True | 995.044 | 3558.885 | 2775.246 | 27.567 |
| 2022 | 2022-03-02 | 0.998 | True | 1118.231 | 3758.546 | 2929.429 | 29.082 |
| 2023 | 2023-02-20, 2023-03-02 | 1.000 | True | 1168.185 | 3923.511 | 3050.979 | 30.378 |
| 2024 | 2024-03-01 | 0.999 | True | 981.640 | 3336.354 | 2568.939 | 25.827 |
| 2025 |  | 0.000 | False | 0.000 | 0.000 | 0.000 | – |
| 2026 | 2026-02-14 | 0.999 | True | 1021.676 | 3717.314 | 2930.376 | 28.826 |

Bank erosion between consecutive usable years:

| span | year0 | year1 | eroded_right_km2 | eroded_left_km2 | accreted_right_km2 | accreted_left_km2 | mean_right_bank_shift_m | mean_left_bank_shift_m |
|---|---|---|---|---|---|---|---|---|
| consecutive | 2016 | 2017 | 175.004 | 119.791 | 1.158 | 22.973 | 1351.315 | 751.764 |
| consecutive | 2017 | 2018 | 6.798 | 71.702 | 194.589 | 115.407 | -1458.401 | -340.209 |
| consecutive | 2018 | 2019 | 180.437 | 3.534 | 24.435 | 167.183 | 1249.494 | -1309.636 |
| consecutive | 2019 | 2020 | 27.552 | 51.868 | 12.424 | 6.133 | 108.149 | 364.012 |
| consecutive | 2020 | 2021 | 6.480 | 12.475 | 55.077 | 324.593 | -25.661 | -2772.006 |
| consecutive | 2021 | 2022 | 9.778 | 298.921 | 82.131 | 26.958 | -560.090 | 2106.538 |
| consecutive | 2022 | 2023 | 80.518 | 147.240 | 9.297 | 53.483 | 552.369 | 725.146 |
| consecutive | 2023 | 2024 | 2.626 | 49.045 | 112.435 | 526.395 | -48.942 | -4498.255 |
| consecutive | 2024 | 2026 | 7.200 | 446.849 | 65.287 | 7.769 | -449.134 | 3404.374 |
| first→last | 2016 | 2026 | 171.656 | 11.526 | 78.696 | 214.333 | 720.455 | -1573.365 |


## Erosion hotspots (first → last usable year, 5 km reaches)
![reaches](figures/reaches.png)

| river | km_from | km_to | eroded_right_km2 | eroded_left_km2 | max_right_retreat_m | max_left_retreat_m |
|---|---|---|---|---|---|---|
| padma | 65.000 | 70.000 | 90.825 | 0.133 | 23293.544 | 2116.652 |
| jamuna | 10.000 | 15.000 | 57.037 | 0.217 | 12658.662 | 497.954 |
| padma | 70.000 | 75.000 | 53.704 | 0.016 | 18936.725 | 51.676 |
| jamuna | 5.000 | 10.000 | 32.588 | 3.770 | 8575.545 | 1841.508 |
| jamuna | 15.000 | 20.000 | 25.949 | 0.067 | 10181.650 | 642.804 |
| jamuna | 55.000 | 60.000 | 5.564 | 16.391 | 3116.200 | 6822.783 |
| jamuna | 80.000 | 85.000 | 1.218 | 18.854 | 621.078 | 5423.090 |
| jamuna | 0.000 | 5.000 | 6.589 | 2.508 | 3364.290 | 1495.669 |
| jamuna | 30.000 | 35.000 | 6.472 | 1.620 | 2630.968 | 1124.454 |
| padma | 55.000 | 60.000 | 7.263 | 0.028 | 1653.809 | 72.002 |

![areas](figures/areas.png)

---
Runtime 3.1 min. Limits: optical imagery only (clouds/haze can hide water; dry season only),
20 m pixels (changes below ~2 pixels are noise), the corridor includes chars, and erosion of
char land inside the corridor is not counted as bank erosion.
