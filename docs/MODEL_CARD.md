# Model card: monthly model

| | |
|---|---|
| Task | Temperature at 15 depths, 0 to 1000 m, from surface fields |
| Type | MLP, 11 inputs, two hidden layers of 128, 15 outputs |
| Area | 5–30°N, 45–105°E, 0.25° grid, water deeper than 1000 m |
| Training data | GLORYS12V1, the 15th of each month, 2019 to 2021 (323,028 profiles) |
| Test data | GLORYS12V1 and Argo, 2022 |
| Files | `artifacts/mlp_model.pt`, `artifacts/sigma.npz`, `artifacts/training.json` |
| Test error | 0.630 °C against GLORYS, 0.961 °C against Argo |

## Suitable for

- Exploring how surface conditions relate to the water below.
- Research and teaching on subsurface reconstruction.
- A baseline for better models.

## Not suitable for

- Cyclone warnings, navigation, fishing advice or any decision about safety.
- Shelf seas, or places outside the area above.
- Day-to-day changes. It was trained on one day per month.
- Real satellite input without testing first. It was trained and scored on GLORYS surface fields.

## Known weaknesses

- Errors are largest between 30 and 125 m, about 1.2 to 1.4 °C against Argo.
- It runs 0.23 °C warm against Argo on average. GLORYS itself runs 0.17 °C warm on the same profiles.
- Error bars are too narrow against floats in the upper 100 m.
- Three training years are few. Unusual years, such as a strong Indian Ocean Dipole, may be handled poorly.
