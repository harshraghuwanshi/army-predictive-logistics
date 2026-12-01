"""End-to-end tests on a small temporary copy of the pipeline.  Run:  pytest -q"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import generate_data, models, preprocess  # noqa: E402
from src.features import build_demand_features, load_processed  # noqa: E402
from src.inventory import inventory_status  # noqa: E402
from src.preprocess import SCHEMAS  # noqa: E402
from src.risk import route_risk  # noqa: E402


@pytest.fixture(scope="session")
def dirs(tmp_path_factory):
    base = tmp_path_factory.mktemp("pipe")
    raw, proc, mod = base / "raw", base / "proc", base / "models"
    generate_data.generate_all(out_dir=raw, verbose=False)
    preprocess.run(raw_dir=raw, out_dir=proc, verbose=False)
    return raw, proc, mod


def test_generator_schema_and_size(dirs):
    raw, _, _ = dirs
    for t, cols in SCHEMAS.items():
        df = pd.read_csv(raw / f"{t}.csv")
        assert list(df.columns) == cols, t
    demand = pd.read_csv(raw / "demand.csv")
    assert 50_000 < len(demand) < 60_000
    assert demand["consumption"].isna().sum() > 0           # planted gaps exist
    assert demand.duplicated(["date", "depot_id", "item_id"]).sum() > 0


def test_generator_is_reproducible(tmp_path):
    a = generate_data.generate_all(out_dir=tmp_path / "a", verbose=False)[3]
    b = generate_data.generate_all(out_dir=tmp_path / "b", verbose=False)[3]
    pd.testing.assert_frame_equal(a, b)


def test_cleaning_removes_planted_issues(dirs):
    _, proc, _ = dirs
    d = pd.read_csv(proc / "demand.csv")
    assert d["consumption"].isna().sum() == 0
    assert d.duplicated(["date", "depot_id", "item_id"]).sum() == 0
    assert (d["closing_stock"] >= 0).all()
    s = pd.read_csv(proc / "shipments.csv")
    assert s["transport_mode"].str.islower().all()
    assert s["actual_hours"].notna().all()


def test_seasonality_is_present(dirs):
    _, proc, _ = dirs
    d = load_processed(proc)["demand"]
    d["month"] = d["date"].dt.month
    fuel_mtn = d[(d.item_id == "I02") & (d.depot_id == "D01")]
    winter = fuel_mtn[fuel_mtn.month.isin([12, 1])]["consumption"].mean()
    summer = fuel_mtn[fuel_mtn.month.isin([6, 7])]["consumption"].mean()
    assert winter > 1.8 * summer


def test_features_have_no_leakage(dirs):
    _, proc, _ = dirs
    data = load_processed(proc)
    f = build_demand_features(data["demand"], data["weather"], data["depots"])
    one = f[(f.depot_id == "D01") & (f.item_id == "I01")].sort_values("date").reset_index(drop=True)
    # lag_1 at row t equals consumption at row t-1, never row t
    assert np.allclose(one["lag_1"].iloc[1:].values, one["consumption"].iloc[:-1].values)
    assert np.allclose(one["target"].iloc[:-7].values, one["consumption"].iloc[7:].values)
    assert f.dropna(subset=["lag_28", "roll_28", "roll_std_7", "target"]).isna().sum().sum() == 0


def test_models_train_and_beat_baseline(dirs, monkeypatch):
    _, proc, mod = dirs
    mod.mkdir(exist_ok=True)
    monkeypatch.setattr(models, "load_processed", lambda: load_processed(proc))
    m = models.run(out_dir=mod, n_estimators=30, verbose=False)
    assert (mod / "metrics.json").exists() and (mod / "demand_rf.pkl").exists()
    dm = m["demand"]["results"]
    assert dm["Random Forest"]["MAE"] < dm["Moving Average (7d)"]["MAE"]
    em = m["eta"]["results"]
    assert em["Random Forest"]["MAE"] < em["Planned hours (as given)"]["MAE"]
    assert m["demand"]["test_period"].startswith("2025")
    # saved model predicts
    data = load_processed(proc)
    f = build_demand_features(data["demand"], data["weather"], data["depots"]).dropna()
    preds = models.predict_demand(f.head(5), "rf", models_dir=mod)
    assert len(preds) == 5 and np.all(preds > 0)


def test_inventory_and_risk(dirs):
    _, proc, _ = dirs
    data = load_processed(proc)
    inv = inventory_status(data["demand"], data["depots"], data["items"])
    assert len(inv) == 8 * 6
    assert set(inv["status"]) <= {"Red", "Amber", "Green"}
    red = inv[inv.status == "Red"]
    assert (red["closing_stock"] < red["reorder_point"]).all()
    risk = route_risk(data["weather"], data["depots"])
    assert risk["risk_score"].between(0, 100).all()
    closed = risk[risk.road_closed == 1]
    assert (closed["risk_score"] >= 40).all()
