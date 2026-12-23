"""Score the monthly model and write `artifacts/metrics.json`.

    python -m oceanembed.evaluate            # recompute every figure and save it
    python -m oceanembed.evaluate --check    # recompute and fail if a saved figure has changed

Two tests, both on 2022, which training never reads:

* Hold-out: every ocean column on 12 mid-month days, against GLORYS12V1.
* Argo: float profiles within 5 days of one of those days, at the nearest grid cell. GLORYS itself
  assimilates Argo, so this checks the model against measurements but is not fully independent of
  the surface fields it reads.
"""
from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd

from oceanembed import basins, config
from oceanembed.climatology import from_bundle
from oceanembed.data import bundle
from oceanembed.models.lgbm_baseline import load_lgbm, predict_lgbm
from oceanembed.models.mlp_profile import load_mlp, predict_mlp
from oceanembed.train.monthly import SEEDS, checkpoint_name
from oceanembed.utils import grids, io
from oceanembed.validation.metrics import compute_metrics

OUT = "metrics.json"
MAX_DAYS = 5
BLOCK_DEG = 5
N_BOOT = 1000
CHECK_TOLERANCE = 2e-3


def _rounded(obj, nd: int = 4):
    if isinstance(obj, dict):
        return {k: _rounded(v, nd) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_rounded(v, nd) for v in obj]
    if isinstance(obj, (float, np.floating)):
        return round(float(obj), nd) if np.isfinite(obj) else None
    return int(obj) if isinstance(obj, np.integer) else obj


def predictions(X: np.ndarray, month: np.ndarray, cell_id: np.ndarray) -> dict[str, np.ndarray]:
    i, j = np.divmod(cell_id, config.N_LON)
    return {"climatology": from_bundle()[month - 1, i, j],
            "lightgbm": predict_lgbm(load_lgbm(), X),
            "mlp": predict_mlp(load_mlp(config.art("mlp_model.pt")), X)}


def bootstrap_skill(truth, pred, clim, blocks) -> dict:
    """95% interval for RMSE and skill, resampling 5-degree boxes so neighbours stay together."""
    _, b = np.unique(blocks, return_inverse=True)
    ok = np.isfinite(truth) & np.isfinite(pred)
    sums = [np.bincount(b, np.where(ok, e, 0).sum(axis=1))
            for e in ((pred - truth) ** 2, (clim - truth) ** 2, np.ones_like(truth))]
    pick = np.random.default_rng(config.SEED).integers(0, len(sums[0]), (N_BOOT, len(sums[0])))
    se, se_clim, n = (s[pick].sum(axis=1) for s in sums)
    rmse, skill = np.sqrt(se / n), 1 - np.sqrt(se / se_clim)
    return {"rmse_ci95": np.percentile(rmse, [2.5, 97.5]).tolist(),
            "skill_ci95": np.percentile(skill, [2.5, 97.5]).tolist(), "blocks": len(sums[0])}


def coverage(truth, pred, sigma) -> dict:
    """Share of measurements inside the error bars. Ideal: 0.683 for 1 sigma, 0.954 for 2."""
    z = np.abs(truth - pred) / sigma
    return {f"within_{k}_sigma": {"overall": np.nanmean(np.where(np.isfinite(z), z <= k, np.nan)),
                                  "by_depth": [np.mean(c[np.isfinite(c)] <= k) for c in z.T]}
            for k in (1, 2)}


def score(truth, preds: dict, sigma, lat, lon) -> dict:
    blocks = (lat // BLOCK_DEG).astype(int) * 100 + (lon // BLOCK_DEG).astype(int)
    out = {name: compute_metrics(truth, p, None if name == "climatology" else preds["climatology"])
           for name, p in preds.items()}
    out["mlp"].update(bootstrap_skill(truth, preds["mlp"], preds["climatology"], blocks))
    out["mlp"]["coverage"] = coverage(truth, preds["mlp"], sigma)
    return out


def _subset(truth, preds, groups: dict) -> dict:
    out = {}
    for name, m in groups.items():
        s = {k: compute_metrics(truth[m], preds[k][m], preds["climatology"][m])
             for k in ("climatology", "mlp")}
        out[name] = {"n_profiles": int(m.sum()), "climatology_rmse": s["climatology"]["rmse"],
                     **{k: s["mlp"][k] for k in ("rmse", "mae", "bias", "corr", "skill_vs_clim")}}
    return out


def holdout() -> dict:
    r = bundle.rows(config.TEST_YEARS)
    i, j = np.divmod(r["cell_id"], config.N_LON)
    lat, lon = config.LAT[i], config.LON[j]
    preds = predictions(r["X"], r["month"], r["cell_id"])
    basin = basins.classify_points(lat, lon)
    seeds = [compute_metrics(r["y"], predict_mlp(load_mlp(config.art(checkpoint_name(s))), r["X"]))
             ["rmse"] for s in SEEDS]
    return {"n_profiles": len(r["y"]), "n_dates": r["n_dates"], "n_columns": r["n_cells"],
            "models": score(r["y"], preds, _sigma_at(i, j), lat, lon),
            "mlp_rmse_by_seed": dict(zip(map(str, SEEDS), seeds)),
            "by_basin": _subset(r["y"], preds, {b: basin == b for b in basins.NAMES}),
            "by_month": _subset(r["y"], preds, {str(m): r["month"] == m for m in range(1, 13)})}


def _sigma_at(i, j) -> np.ndarray:
    with np.load(config.art("sigma.npz")) as z:
        return z["sigma"][i, j].astype("float64")


def argo_matches() -> dict:
    """Argo profiles paired with the dataset column and day they are scored at."""
    df = io.load_table(config.art("argo_test"))
    df["date"] = pd.to_datetime(df["date"])
    wide = df.pivot_table(index=["lat", "lon", "date"], columns="depth_idx", values="temp")
    wide = wide.reindex(columns=range(config.N_DEPTHS))
    lat, lon, date = (wide.index.get_level_values(k).to_numpy() for k in ("lat", "lon", "date"))
    b = bundle.load()
    gap = np.abs((date.astype("datetime64[D]")[:, None] - b["dates"][None]).astype(int))
    cell = np.array([grids.latlon_to_cell_id(a, o) for a, o in zip(lat, lon)])
    column = np.searchsorted(b["cell_id"], cell).clip(max=b["cell_id"].size - 1)
    keep = (gap.min(axis=1) <= MAX_DAYS) & (b["cell_id"][column] == cell)
    return {"n_available": len(wide), "truth": wide.to_numpy()[keep], "lat": lat[keep],
            "lon": lon[keep], "t": gap.argmin(axis=1)[keep], "column": column[keep],
            "cell_id": cell[keep]}


def argo() -> dict:
    a, b = argo_matches(), bundle.load()
    r = bundle.rows(config.TRAIN_YEARS + config.TEST_YEARS)
    row = a["t"] * r["n_cells"] + a["column"]
    preds = predictions(r["X"][row], r["month"][row], a["cell_id"])
    preds["glorys"] = b["temp"][a["t"], a["column"]]
    i, j = np.divmod(a["cell_id"], config.N_LON)
    return {"n_available": a["n_available"], "n_profiles": len(row), "max_days": MAX_DAYS,
            "n_by_depth": np.isfinite(a["truth"]).sum(axis=0).tolist(),
            "models": score(a["truth"], preds, _sigma_at(i, j), a["lat"], a["lon"])}


def run() -> dict:
    return _rounded({"depths_m": list(config.DEPTHS), "test_years": config.TEST_YEARS,
                     "served": io.load_json(config.art("training.json"))["served"],
                     "climatology": f"per cell and calendar month, {config.TRAIN_YEARS[0]}-"
                                    f"{config.TRAIN_YEARS[-1]}",
                     "holdout": holdout(), "argo": argo()})


def report(m: dict) -> str:
    lines = []
    for key, title in (("holdout", "2022 hold-out against GLORYS"), ("argo", "2022 Argo floats")):
        s = m[key]
        lines += [f"{title}: {s['n_profiles']:,} profiles",
                  f"  {'model':<12}{'RMSE':>8}{'MAE':>8}{'bias':>8}{'corr':>7}{'skill':>8}"]
        for name, v in s["models"].items():
            skill = "" if v["skill_vs_clim"] is None else f"{v['skill_vs_clim']:+.1%}"
            lines.append(f"  {name:<12}{v['rmse']:>8.3f}{v['mae']:>8.3f}{v['bias']:>+8.3f}"
                         f"{v['corr']:>7.3f}{skill:>8}")
        c = s["models"]["mlp"]["coverage"]
        lines += [f"  error bars: {c['within_1_sigma']['overall']:.1%} inside 1 sigma, "
                  f"{c['within_2_sigma']['overall']:.1%} inside 2 sigma", ""]
    return "\n".join(lines)


def differences(saved, fresh, path: str = "") -> list[str]:
    """Where two metric trees disagree by more than the tolerance."""
    if isinstance(saved, dict) and isinstance(fresh, dict):
        return [d for k in sorted(set(saved) | set(fresh))
                for d in differences(saved.get(k), fresh.get(k), f"{path}/{k}")]
    if isinstance(saved, list) and isinstance(fresh, list) and len(saved) == len(fresh):
        return [d for k, (a, b) in enumerate(zip(saved, fresh))
                for d in differences(a, b, f"{path}/{k}")]
    if isinstance(saved, float) and isinstance(fresh, float):
        return [] if abs(saved - fresh) <= CHECK_TOLERANCE else [f"{path}: {saved} -> {fresh}"]
    return [] if saved == fresh else [f"{path}: {saved} -> {fresh}"]


def main() -> int:
    p = argparse.ArgumentParser(description="Score the monthly model on 2022")
    p.add_argument("--check", action="store_true", help="compare with the saved figures")
    args = p.parse_args()
    fresh = run()
    print(report(fresh))
    if not args.check:
        print("saved", io.save_json(fresh, config.art(OUT)))
        return 0
    diff = differences(io.load_json(config.art(OUT)), fresh)
    print("\n".join(diff) if diff else f"all figures match artifacts/{OUT}")
    return int(bool(diff))


if __name__ == "__main__":
    sys.exit(main())
