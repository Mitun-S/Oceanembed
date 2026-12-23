"""Train the monthly model from the shipped dataset.

    python -m oceanembed.train.monthly

1. Fit on 2019-2020 and score on 2021. This picks the number of epochs (MLP), the number of trees
   (LightGBM) and which of the two models is served.
2. Refit on 2019-2021 with those settings.
3. Set the error bars from the 2021 residuals, which the step-1 model never trained on.

2022 is not read here. `python -m oceanembed.evaluate` scores it.
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import torch
import torch.nn as nn
from scipy.ndimage import uniform_filter

from oceanembed import config
from oceanembed.climatology import from_bundle
from oceanembed.data import bundle
from oceanembed.models import lgbm_baseline as gbm
from oceanembed.models.mlp_profile import MLPProfile, predict_mlp
from oceanembed.utils import io

FIT_YEARS, VAL_YEARS = (2019, 2020), (2021,)
SEEDS = (42, 43, 44)
MAX_EPOCHS, PATIENCE, BATCH = 40, 10, 1024


def rmse(pred: np.ndarray, truth: np.ndarray) -> float:
    return float(np.sqrt(np.mean((pred - truth) ** 2)))


def checkpoint_name(seed: int) -> str:
    """The served model is the first seed; the others measure seed-to-seed spread."""
    return "mlp_model.pt" if seed == SEEDS[0] else f"mlp_model_seed{seed}.pt"


def fit_mlp(X, y, *, seed: int, epochs: int, val=None) -> tuple[MLPProfile, list[float]]:
    """Train for `epochs`. With `val=(X, y)`, stop early and return the best epoch's weights."""
    torch.manual_seed(seed)
    model = MLPProfile()
    model.set_norm_stats(X.mean(0), X.std(0), y.mean(0), y.std(0))
    Xz = model.normalize(torch.from_numpy(X))
    yz = (torch.from_numpy(y) - model.targ_mean) / model.targ_std
    opt = torch.optim.Adam(model.parameters(), lr=config.MLP["lr"])
    history, best = [], None
    for _ in range(epochs):
        model.train()
        order = torch.randperm(len(Xz))
        for i in range(0, len(Xz), BATCH):
            b = order[i:i + BATCH]
            opt.zero_grad()
            nn.functional.mse_loss(model(Xz[b]), yz[b]).backward()
            opt.step()
        if val is not None:
            history.append(rmse(predict_mlp(model, val[0]), val[1]))
            if history[-1] == min(history):
                best = {k: v.clone() for k, v in model.state_dict().items()}
            elif len(history) - int(np.argmin(history)) > PATIENCE:
                break
    if best is not None:
        model.load_state_dict(best)
    model.eval()
    return model, history


def error_map(residual: np.ndarray, cell_id: np.ndarray) -> np.ndarray:
    """(100, 240, 15) one-sigma error: root-mean-square residual in a 5 x 5 cell neighbourhood."""
    shape = (config.N_LAT, config.N_LON, config.N_DEPTHS)
    total, count = np.zeros(shape), np.zeros(shape[:2])
    i, j = np.divmod(cell_id, config.N_LON)
    np.add.at(total, (i, j), residual.astype("float64") ** 2)
    np.add.at(count, (i, j), 1)
    size = 5
    total = uniform_filter(total, size=(size, size, 1), mode="constant")
    near = uniform_filter(count, size=size, mode="constant")
    with np.errstate(invalid="ignore", divide="ignore"):
        sigma = np.sqrt(total / near[..., None])
    sigma[count == 0] = np.nan
    return sigma.astype("float32")


def main() -> None:
    argparse.ArgumentParser(description=__doc__.split("\n")[0]).parse_args()
    t0 = time.time()
    fit, val = bundle.rows(FIT_YEARS), bundle.rows(VAL_YEARS)
    i, j = np.divmod(val["cell_id"], config.N_LON)
    clim = rmse(from_bundle(FIT_YEARS)[val["month"] - 1, i, j], val["y"])
    print(f"validation year {VAL_YEARS[0]}: climatology {clim:.4f} degC")

    epochs, scores, residuals = [], [], []
    for seed in SEEDS:
        model, hist = fit_mlp(fit["X"], fit["y"], seed=seed, epochs=MAX_EPOCHS,
                              val=(val["X"], val["y"]))
        epochs.append(int(np.argmin(hist)) + 1)
        scores.append(min(hist))
        residuals.append(predict_mlp(model, val["X"]) - val["y"])
        print(f"  MLP seed {seed}: {scores[-1]:.4f} degC at epoch {epochs[-1]}")

    boosters = gbm.train_boosters(fit["X"], fit["y"], val["X"], val["y"])
    trees = [int(b.best_iteration) for b in boosters]
    gbm_score = rmse(gbm.predict_lgbm(boosters, val["X"]), val["y"])
    print(f"  LightGBM  : {gbm_score:.4f} degC, trees per depth {trees}")

    served = "mlp" if np.mean(scores) <= gbm_score else "lightgbm"
    n_epochs = int(np.median(epochs))
    print(f"served model: {served}; refitting on {config.TRAIN_YEARS}")

    full = bundle.rows(config.TRAIN_YEARS)
    for seed in SEEDS:
        model, _ = fit_mlp(full["X"], full["y"], seed=seed, epochs=n_epochs)
        torch.save(model.state_dict(), config.art(checkpoint_name(seed)))
    gbm.save_lgbm(gbm.refit(full["X"], full["y"], trees))

    sigma = error_map(residuals[0], val["cell_id"])
    np.savez_compressed(config.art("sigma.npz"), sigma=sigma.astype("float16"))
    io.save_json({
        "dataset": "data/monthly_glorys.npz (GLORYS12V1, mid-month days)",
        "selection": {"fit_years": list(FIT_YEARS), "validation_years": list(VAL_YEARS),
                      "climatology_rmse": round(clim, 4),
                      "mlp_rmse_by_seed": {str(s): round(v, 4) for s, v in zip(SEEDS, scores)},
                      "mlp_best_epoch_by_seed": {str(s): e for s, e in zip(SEEDS, epochs)},
                      "lightgbm_rmse": round(gbm_score, 4)},
        "served": served,
        "refit": {"years": list(config.TRAIN_YEARS), "epochs": n_epochs, "trees": trees},
        "sigma": "RMS residual of the 2019-2020 model on 2021, 5 x 5 cell neighbourhood",
    }, config.art("training.json"))
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
