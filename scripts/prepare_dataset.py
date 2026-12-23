"""Rebuild data/monthly_glorys.npz from the GLORYS12V1 files in data/raw/.

    python -m oceanembed.data.download_glorys      # about 2.6 GB, needs a free Copernicus account
    python scripts/prepare_dataset.py
    python scripts/prepare_dataset.py --synthetic  # try the steps on made-up data, in a new file
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "src"), HERE]
from oceanembed import config  # noqa: E402
from oceanembed.data import preprocess  # noqa: E402
from oceanembed.features import build_samples  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description="Rebuild the monthly dataset")
    p.add_argument("--synthetic", action="store_true", help="use generated data, for testing only")
    if p.parse_args().synthetic:
        from make_synthetic_glorys import main as make_synthetic

        make_synthetic()
        grids = preprocess.run(os.path.join(config.DATA_RAW, "synthetic_glorys.nc"),
                               os.path.join(config.DATA_PROCESSED, "synthetic_grids.npz"))
        build_samples.run(grids, os.path.join(config.DATA_PROCESSED, "synthetic_monthly.npz"))
        return
    if not glob.glob(os.path.join(config.DATA_RAW, "glorys_*.nc")):
        raise SystemExit("No glorys_*.nc in data/raw/. Run `python -m "
                         "oceanembed.data.download_glorys` first.")
    build_samples.run(preprocess.run())


if __name__ == "__main__":
    main()
