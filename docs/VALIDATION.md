# Validation

All monthly scores come from `python -m oceanembed.evaluate`, which writes `artifacts/metrics.json`. Add `--check` to recompute them and compare with the saved file. CI does this on every push.

## Split

| Years | Used for |
|---|---|
| 2019, 2020 | fitting |
| 2021 | choosing the training length and the model, and setting the error bars |
| 2019 to 2021 | the final fit |
| 2022 | scoring only |

Rows are split by year, never at random. Neighbouring cells on the same day are nearly identical, so a random split would let the model see its own test.

## Choosing the model (2021)

| Model | RMSE |
|---|---|
| Climatology | 1.240 °C |
| LightGBM | 0.677 °C |
| MLP, three seeds | 0.660, 0.659, 0.662 °C |

The MLP was chosen on this table, before 2022 was scored.

## Test year 2022

**Against GLORYS**, 107,676 profiles (8,973 columns on 12 days):

| | RMSE | MAE | Bias | Correlation | Skill |
|---|---|---|---|---|---|
| MLP (used) | 0.630 °C | 0.403 °C | +0.007 °C | 0.941 | 41.2% (36.4 to 45.2) |
| LightGBM | 0.636 °C | 0.399 °C | +0.012 °C | 0.939 | 40.6% |
| Climatology | 1.071 °C | 0.701 °C | +0.090 °C | 0.825 | 0 |

**Against Argo**, 806 profiles within 5 days of a model day:

| | RMSE | MAE | Bias | Correlation | Skill |
|---|---|---|---|---|---|
| MLP (used) | 0.961 °C | 0.611 °C | +0.228 °C | 0.912 | 24.7% (18.4 to 30.4) |
| LightGBM | 0.969 °C | 0.621 °C | +0.244 °C | 0.909 | 24.0% |
| Climatology | 1.275 °C | 0.833 °C | +0.281 °C | 0.828 | 0 |
| GLORYS itself | 0.819 °C | 0.514 °C | +0.172 °C | 0.930 | 35.8% |

- **Skill** is 1 − RMSE ÷ climatology RMSE. Climatology is the 2019 to 2021 mean for the same cell and month.
- **Ranges** are 95% bootstrap intervals that resample 5° boxes, because nearby cells are not independent.
- **Correlation** is computed at each depth and then averaged. Pooling depths would give a flattering number, since any model knows deep water is cold.
- The two models are too close to call one better than the other.

**By basin (GLORYS).** Arabian Sea 0.672 °C against 1.082 for climatology. Bay of Bengal 0.537 °C against 1.053.

**By depth (Argo).**

| Depth (m) | 5 | 10 | 20 | 30 | 50 | 75 | 100 | 125 | 150 | 200 | 300 | 500 | 700 | 1000 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Model RMSE (°C) | 0.53 | 0.61 | 1.05 | 1.24 | 1.37 | 1.33 | 1.29 | 1.17 | 1.01 | 0.85 | 0.74 | 0.36 | 0.31 | 0.21 |
| Climatology | 0.86 | 0.88 | 1.24 | 1.45 | 1.64 | 1.74 | 1.82 | 1.73 | 1.53 | 1.13 | 0.92 | 0.53 | 0.37 | 0.24 |

Only 12 floats sampled 0 m, so that level is left out here.

## Error bars

| | Within 1σ (ideal 68%) | Within 2σ (ideal 95%) |
|---|---|---|
| GLORYS 2022 | 69% | 93% |
| Argo 2022 | 60% | 83% |

They fit GLORYS well. They are too narrow for floats, above all near the surface: 50% of values fall within 2σ at 5 m, against 95% or more from 500 m down. They do not include GLORYS's own error or the days between a float and the model day.

## What the Argo test does and does not show

The model never saw a float profile. GLORYS did take in Argo data, so the training targets carry some of the same information. The test is a check against real measurements, but it is not fully independent.

## The daily model

These scores were recorded in the original project. They cannot be reproduced here, because the weights and the daily data were not published. Test period: 1 April to 23 June 2026, 963 Argo profiles.

| Training length chosen on | Seeds 42, 43, 44 | Mean RMSE |
|---|---|---|
| A separate validation block | 0.997, 0.976, 0.957 °C | **0.976 °C** |
| The test period itself | 0.906, 0.902, 0.904 °C | 0.904 °C |

- The original headline was 0.906 °C. It belongs to the second row, so it is optimistic. The first row also trained on fewer days, which explains part of the gap.
- Climatology scores 1.189 °C on the same profiles, or 1.036 °C on the 896 where a real per-cell climatology exists.
- Removing salinity made it worse in all three seeds. Removing currents or wind had no consistent effect.
- The extra error from using satellite fields instead of GLORYS fields was 0.029, 0.028 and 0.001 °C across the seeds, too uneven to state as one number.
- After calibration, 91% of values fell within 2σ, from 80 to 96% by depth.

Do not rank the daily and monthly models by these numbers. They use different years, inputs and profiles.

## Corrections to the original results

| Before | Now |
|---|---|
| Skill of about 63% on GLORYS, measured against one average profile for the whole basin | 41%, measured against the average for each cell and month |
| Training stopped using a random sample of rows | Stopped using a separate year |
| The better of two models was picked on the test year | Picked on 2021 |
| Error bars from dropout, 1.6 to 3.5 times too narrow against Argo | Error bars from errors on an unseen year |
| Argo described as fully independent | The link through GLORYS is stated |
| Data source guessed from which files were on disk | Recorded in `training.json` when the model is trained |
