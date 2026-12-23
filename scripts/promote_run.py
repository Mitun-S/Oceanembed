"""Make one tagged training run the model that everything else loads.

    python scripts/promote_run.py --list
    python scripts/promote_run.py --tag sat_7ch_s42

Training writes tagged files such as `tscast_stage1_sat_7ch_s42.pt`, so experiments can sit side by
side. The predictor, the exporter and stage 2 read the untagged `tscast_stage1.pt`. This copies one
to the other. A run is refused unless its metrics file shows that the epoch was chosen on a
validation block kept apart from the test period.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from oceanembed import config  # noqa: E402

REQUIRED_PROTOCOL = "embargoed_v3_val_carved"
STAGES = ("stage1", "stage2")


def available(stage: str = "stage1") -> list[str]:
    """Tags that have both a checkpoint and a metrics file."""
    pre, post = f"tscast_{stage}_", "_metrics.json"
    tags = [f[len(pre):-len(post)] for f in sorted(os.listdir(config.ARTIFACTS))
            if f.startswith(pre) and f.endswith(post)]
    return [t for t in tags if os.path.exists(config.art(f"{pre}{t}.pt"))]


def promote(tag: str, stage: str = "stage1", rescore: str | None = None) -> None:
    ckpt = config.art(f"tscast_{stage}_{tag}.pt")
    metrics = config.art(f"tscast_{stage}_{tag}_rescore_{rescore}.json" if rescore
                         else f"tscast_{stage}_{tag}_metrics.json")
    for p in (ckpt, metrics):
        if not os.path.exists(p):
            raise SystemExit(f"{p} does not exist. Available {stage} tags: "
                             f"{', '.join(available(stage)) or 'none'}")
    with open(metrics, encoding="utf-8") as f:
        m = json.load(f)
    if m.get("protocol") != REQUIRED_PROTOCOL:
        raise SystemExit(f"Refusing to promote {tag!r}: its protocol is {m.get('protocol')!r}, not "
                         f"{REQUIRED_PROTOCOL!r}, so its score may depend on the test period. "
                         "Retrain it with the current training script.")
    out = config.art(f"tscast_{stage}.pt")
    shutil.copy2(ckpt, out)
    with open(out, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    m.update(promoted_from=tag, promoted_metrics_source=os.path.basename(metrics),
             promoted_at=dt.datetime.now().replace(microsecond=0).isoformat(),
             checkpoint_sha256=sha)
    with open(config.art(f"tscast_{stage}_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(m, f, indent=2)
    print(f"promoted {tag} to {out}, RMSE {m.get('metrics', {}).get('overall', {}).get('rmse')}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Promote a tagged training run")
    ap.add_argument("--tag")
    ap.add_argument("--stage", default="stage1", choices=STAGES)
    ap.add_argument("--list", action="store_true", help="show the tags that can be promoted")
    ap.add_argument("--rescore", metavar="PROTOCOL",
                    help="use the metrics file written by rescore_checkpoint.py")
    a = ap.parse_args()
    if a.list:
        for stage in STAGES:
            print(f"{stage}: {', '.join(available(stage)) or 'none'}")
    elif a.tag:
        promote(a.tag, a.stage, a.rescore)
    else:
        ap.error("give --tag or --list")


if __name__ == "__main__":
    main()
