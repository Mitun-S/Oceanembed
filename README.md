<h1 align="center">OceanEmbed</h1>
<p align="center"><b>What is the ocean's temperature below the surface?</b><br>
Estimated at 15 depths, down to 1000 m, from what satellites can see at the top.</p>

![The overview page](docs/img/overview.png)

## The problem, in four lines

- Satellites measure the **surface** of the sea every day. They cannot see below it.
- Argo floats do measure below, but they are far apart. Most of the North Indian Ocean has no float nearby on a given day.
- Cyclones, fisheries and sonar all depend on the water **underneath**.
- OceanEmbed learns the link between the two, and gives every estimate an error bar.

It covers 5–30°N, 45–105°E on a 0.25° grid, where the water is deeper than 1000 m.

## How good is it?

Trained on 2019 to 2021. Tested on 2022, which played no part in training or in choosing the model.

| 2022 test | Climatology RMSE | **Model RMSE** | Error removed (95% range) | MAE | Bias | Correlation |
|---|---|---|---|---|---|---|
| GLORYS reanalysis, 107,676 profiles | 1.071 °C | **0.630 °C** | 41% (36 to 45%) | 0.403 °C | +0.007 °C | 0.941 |
| Argo floats, 806 profiles | 1.275 °C | **0.961 °C** | 25% (18 to 30%) | 0.611 °C | +0.228 °C | 0.912 |

*Climatology* is the average for the same place and month, and is the score to beat. GLORYS itself scores 0.819 °C against the same floats, which is about the best a model trained on it can do.

Check these numbers yourself, in under a minute:

```powershell
python -m oceanembed.evaluate --check
```

## Open the app

| Step | Windows | macOS or Linux |
|---|---|---|
| 1 | On this page choose **Code → Download ZIP**, then extract it | Download and unzip, or `git clone` |
| 2 | Double-click **`START_APP.bat`** | In a terminal in the folder: `sh start_app.sh` |
| 3 | The first start downloads Python packages, which takes a few minutes. Later starts take seconds | same |
| 4 | The app opens in the browser | same |
| 5 | To stop, close the black window | Press Ctrl+C |

The dataset and the trained model come with the repository, so there is nothing else to download. If Windows shows "Windows protected your PC", choose **More info → Run anyway**.

## Use it, step by step

Pick a **date** in the sidebar first. It applies to every page. The twelve dates are all from the test year.

### 1. 3-D ocean: see the whole basin

Drag to orbit, scroll to zoom, and click the water to get its profile below the scene. Switch to **error bar** to see where the model is least sure, or to **26 °C layer** for the shape of the warm layer that feeds storms.

![3-D ocean](docs/img/ocean3d.png)

### 2. Profile: look under one point

1. Click any coloured cell on the map.
2. Read the chart from top to bottom. Cyan is the model, green is GLORYS, orange is the usual temperature for that month.
3. The shaded band is the model's error bar (±1σ).
4. **Download CSV** saves the numbers.

![Profile](docs/img/profile.png)

### 3. Depth maps: one level at a time

Choose what to show and slide the depth. **Anomaly** is the difference from the usual value for that month. **Model minus GLORYS** shows where the model is wrong.

![Depth maps](docs/img/maps.png)

### 4. Section: cut the ocean along a line

Pick a ready-made line or enter your own end points. White lines are isotherms.

![Section](docs/img/section.png)

### 5. Cyclone heat: how much fuel is there for a storm?

Heat stored in water warmer than 26 °C, the depth of that layer, and total heat to 700 m.

![Cyclone heat](docs/img/cyclone.png)

### 6. Eddies and fronts

Rotating water found from the surface currents, and sharp temperature edges.

![Eddies and fronts](docs/img/events.png)

### 7. Where to measure

Ranks places where the water is unusual, the model is unsure and no float has been near. The sliders change how much each reason counts.

![Where to measure](docs/img/measure.png)

### 8. What if

Shift the surface at one point and see how the model's profile responds. This shows how the model behaves, not how the ocean would.

![What if](docs/img/whatif.png)

### 9. Validation

Every score, by depth, basin and month, with a check of the error bars.

![Validation](docs/img/validation.png)

## How it works

```mermaid
flowchart LR
  G[GLORYS12V1<br/>48 days, 2019 to 2022] --> P[Regrid<br/>0.25°, 15 depths]
  P --> D[(data/monthly_glorys.npz)]
  D -->|2019 to 2020| F[Fit MLP and LightGBM]
  D -->|2021| S[Select<br/>epochs, trees, model]
  F --> S
  S --> R[Refit on 2019 to 2021]
  S --> E[Error bars<br/>from 2021 errors]
  D -->|2022| T[Score once]
  A[Argo floats, 2022] --> T
  R --> T
  E --> T
  T --> M[(artifacts/metrics.json)]
  R --> U[App]
  E --> U
  M --> U
```

| Step | What happens | Why |
|---|---|---|
| 1. Prepare | GLORYS is put on one grid and packed into a 16 MB file | A fresh copy can train and test without an account or a download |
| 2. Fit | An MLP and LightGBM learn 15 temperatures from 11 inputs: five surface fields, position and season | Two very different models show whether the result depends on the method |
| 3. Select | 2021 decides the training length and which model is used | The test year stays untouched |
| 4. Refit | The chosen settings are trained again on all three years | Uses all the data allowed |
| 5. Error bars | Taken from the 2021 errors, cell by cell and depth by depth | They come from real mistakes on unseen data |
| 6. Score | 2022 against GLORYS and Argo | A year the model never saw |

More detail: [architecture](docs/ARCHITECTURE.md) · [validation](docs/VALIDATION.md) · [model card](docs/MODEL_CARD.md)

## Run it from the command line

Needs Python 3.11 or newer.

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

| To do this | Run |
|---|---|
| Open the app | `streamlit run app/main.py` |
| Train again from the shipped data (about 10 minutes on a CPU) | `python -m oceanembed.train.monthly` |
| Score and rewrite `artifacts/metrics.json` | `python -m oceanembed.evaluate` |
| Run the tests | `pytest -n auto` |
| Rebuild the dataset from GLORYS (free Copernicus Marine account, about 2.6 GB) | `pip install -r requirements-data.txt`, then `python -m oceanembed.data.download_glorys`, then `python scripts/prepare_dataset.py` |

Tests that need satellite downloads or daily-model weights are skipped when those files are absent.

## Limits

- **It is trained on a reanalysis, not on measurements.** It inherits GLORYS's errors. GLORYS also takes in Argo data, so the Argo test is not fully independent.
- **The app runs on GLORYS surface fields.** Real satellite fields differ, and the monthly model has not been scored on them here.
- **The largest errors are between 30 and 125 m**, about 1.2 to 1.4 °C against Argo, where temperature changes fastest with depth.
- **Error bars are too narrow against floats near the surface.** Over all depths, 83% of Argo values fall inside 2σ, where 95% would be ideal.
- **No shelf seas.** Water shallower than 1000 m is left blank.
- **One day per month**, so it cannot follow a storm or an eddy from day to day.

## The daily satellite model

`src/oceanembed/tscast/` holds a second model: a 3-D CNN that reads 11 days of real satellite maps. Its code is complete, but its trained weights and daily data were never published, so **its scores cannot be reproduced from this repository**. The recorded result is about **0.98 °C** against 963 Argo profiles, averaged over three runs. An earlier figure of 0.906 °C chose its training length on the test period, so it is too optimistic. Details are in [validation](docs/VALIDATION.md#the-daily-model).

## What is where

| Folder | What is in it |
|---|---|
| `START_APP.bat`, `start_app.sh` | set up and open the app |
| `app/` | the app: one file per page in `app/views/` |
| `src/oceanembed/` | data, models, training, scoring, physics and event detection |
| `src/oceanembed/tscast/` | the daily satellite model |
| `data/monthly_glorys.npz` | the dataset |
| `artifacts/` | trained models, error bars, scores and Argo profiles |
| `scripts/` | data downloads and daily-model experiments |
| `tests/` | the tests, run on every push |
| `docs/` | architecture, validation, model card, screenshots |

## Data and credits

- **GLORYS12V1** ocean reanalysis: E.U. Copernicus Marine Service Information, `cmems_mod_glo_phy_my_0.083deg_P1D-m`.
- **Argo** float data were collected and made freely available by the International Argo Program and the national programs that contribute to it.
- **three.js** (MIT licence) draws the 3-D page.

This repository continues [darshanseenivasakumar/oceanembed](https://github.com/darshanseenivasakumar/oceanembed), built by Darshan Seenivasakumar, Arjhun and the OceanEmbed team.
