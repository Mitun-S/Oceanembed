"""Promotion copies a tagged run to the untagged name, and only when its split was fair."""
import importlib.util
import json
import os

import pytest

from oceanembed import config

_SPEC = importlib.util.spec_from_file_location(
    "promote_run", os.path.join(os.path.dirname(__file__), "..", "scripts", "promote_run.py"))
promote_run = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(promote_run)


@pytest.fixture
def artifacts(tmp_path, monkeypatch):
    """Point config.ARTIFACTS at a temporary folder, so the real one is never touched."""
    monkeypatch.setattr(config, "ARTIFACTS", str(tmp_path))
    return tmp_path


def _run(folder, tag, protocol=promote_run.REQUIRED_PROTOCOL):
    (folder / f"tscast_stage1_{tag}.pt").write_bytes(b"checkpoint")
    (folder / f"tscast_stage1_{tag}_metrics.json").write_text(
        json.dumps({"protocol": protocol, "metrics": {"overall": {"rmse": 0.9}}}), "utf-8")


@pytest.mark.parametrize("protocol", ["embargoed_v2", "boundary_overlap_v1", None])
def test_a_run_selected_on_the_test_period_is_refused(artifacts, protocol):
    _run(artifacts, "leaky", protocol)
    with pytest.raises(SystemExit, match="Refusing"):
        promote_run.promote("leaky")
    assert not (artifacts / "tscast_stage1.pt").exists()


def test_a_fair_run_is_copied_and_stamped(artifacts):
    _run(artifacts, "good")
    promote_run.promote("good")
    m = json.loads((artifacts / "tscast_stage1_metrics.json").read_text("utf-8"))
    assert (artifacts / "tscast_stage1.pt").read_bytes() == b"checkpoint"
    assert m["promoted_from"] == "good" and len(m["checkpoint_sha256"]) == 64


def test_an_unknown_tag_lists_the_real_ones(artifacts):
    _run(artifacts, "real")
    with pytest.raises(SystemExit, match="real"):
        promote_run.promote("typo")


def test_stage2_refuses_to_run_without_a_promoted_baseline(artifacts):
    from oceanembed.tscast.train import train_stage2 as T
    with pytest.raises(SystemExit) as e:
        T._stage1_comparison()
    msg = str(e.value)
    assert "REFUSING" in msg
    assert "promote_run.py" in msg, "the error must say how to fix it"


def test_stage2_reads_the_canonical_name_not_a_tagged_one(artifacts):
    """Tagged files are experiments; the unsuffixed name is the shipped model. Reading a tag here
    is how the two machines drifted apart in the first place.
    """
    import json as _json
    from oceanembed.tscast.train import train_stage2 as T
    (artifacts / "tscast_stage1_metrics.json").write_text(_json.dumps(
        {"metrics": {"overall": {"rmse": 0.8793, "skill_rmse_ratio": 0.2827, "n": 12829}},
         "promoted_from": "7ch_repro", "checkpoint_sha256": "a" * 64}), encoding="utf-8")
    b = T._stage1_comparison()
    assert b["stage1_rmse"] == 0.8793
    assert b["promoted_from"] == "7ch_repro", "provenance of the baseline must travel with it"
