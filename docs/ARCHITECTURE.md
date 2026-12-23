# Architecture

## The monthly model

Everything the app shows comes from this path.

| Stage | Code | Input | Output |
|---|---|---|---|
| Download | `data/download_glorys.py` | Copernicus Marine | `data/raw/glorys_*.nc` |
| Regrid | `data/preprocess.py` | NetCDF, 1/12° | `data/processed/grids.npz`, 0.25°, 15 depths |
| Pack | `features/build_samples.py`, `data/bundle.py` | `grids.npz` | `data/monthly_glorys.npz` |
| Train | `train/monthly.py` | the bundle, 2019 to 2021 | models, `sigma.npz`, `training.json` |
| Score | `evaluate.py` | the bundle for 2022, `argo_test.parquet` | `metrics.json` |
| Predict | `inference/predict.py` | a date and a place | profile or whole field |
| Show | `app/` | `predict.py`, `metrics.json` | the app |

A fresh copy starts at the Train stage. The first three are only needed to rebuild the data.

**Grid.** `config.py` fixes it: 100 × 240 cells of 0.25°, and depths 0, 5, 10, 20, 30, 50, 75, 100, 125, 150, 200, 300, 500, 700 and 1000 m.

**Dataset.** The 15th of each month from January 2019 to December 2022: 48 days × 8,973 columns. A column is kept only when it has water at all 15 depths. Values are stored as 16-bit integers with a precision of 0.001 °C.

**Inputs (11).** Surface temperature, salinity, sea level and two current components; position as sine and cosine of latitude and longitude; day of year as sine and cosine.

**Models.** An MLP with two hidden layers of 128 units and 0.2 dropout, which stores its own input scaling, and LightGBM with one booster per depth. The MLP is the one the app uses, because it had the lower error on 2021. LightGBM is saved as text, not as a pickle, so loading it cannot run code.

**Error bars.** The model fitted on 2019 and 2020 is compared with 2021. The root-mean-square error in each 5 × 5 cell neighbourhood, at each depth, is the 1σ error bar.

## The app

`app/main.py` starts one Streamlit app with ten pages. `app/data.py` is the only file that calls the model, and caches results. Pages in `app/views/` lay out controls and charts. No score is typed into a page: each one is read from `artifacts/metrics.json` or `artifacts/daily_model_results.json`.

## The daily model

`tscast/` trains a 3-D CNN on an 11-day window of 17 × 17 cells with seven channels: temperature, salinity, sea level, two current and two wind components. It starts from climatology and predicts a correction and an error bar.

| Step | Code |
|---|---|
| Download | `scripts/download_daily.py` |
| Build the bundles | `tscast/daily_pipeline.py`, `tscast/sat_daily_pipeline.py` |
| Check them | `scripts/verify_daily_bundle.py`, `scripts/verify_sat_bundle.py` |
| Train | `tscast/train/train_stage1.py` (temperature), `train_stage2.py` (adds salinity) |
| Choose a run | `scripts/promote_run.py`, which refuses runs selected on the test period |
| Calibrate the error bars | `scripts/calibrate_uncertainty.py` |
| Export and serve | `export/netcdf.py`, `api/` |

The trained weights and daily bundles are not in the repository. Until they are rebuilt, `api/` and the daily scripts stop with a message that names the missing file.

## Analysis modules

| Module | What it does | Used by the app |
|---|---|---|
| `derived/heat_content.py` | cyclone heat potential, ocean heat content | yes |
| `derived/transect.py` | sections and isotherms | yes |
| `events/eddy.py`, `events/fronts.py` | eddies and fronts | yes |
| `products/observation_priority.py` | where to measure | yes |
| `events/heatwave.py`, `events/upwelling.py`, `derived/acoustics.py`, `derived/cyclone.py`, `derived/inversion.py` | heatwaves, upwelling, sound speed, storm cooling, inversions | no: they need daily, wind or salinity data |
| `reliability/` | calibration, unusual-input detection, float assimilation experiments | no |
