"""Training and evaluation for demand forecasting and delivery-time estimation.

Both tasks: chronological split (train 2023-2024, test 2025), two baselines,
Linear Regression and Random Forest, scored with MAE / RMSE / R².

Run:  python -m src.models
"""
import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from .config import MODELS_DIR, RANDOM_SEED, TEST_START
from .features import (build_demand_features, build_eta_features, demand_matrix,
                       eta_matrix, load_processed)


def scores(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mape = float(np.mean(np.abs((y_true - y_pred) / np.clip(np.abs(y_true), 1e-6, None))) * 100)
    return {"MAE": round(float(mean_absolute_error(y_true, y_pred)), 3),
            "RMSE": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 3),
            "R2": round(float(r2_score(y_true, y_pred)), 4),
            "MAPE_pct": round(mape, 2)}


def _split(df):
    cut = pd.Timestamp(TEST_START)
    return df[df["date"] < cut], df[df["date"] >= cut]


def _fit_eval(X_tr, y_tr, X_te, y_te, seed=RANDOM_SEED, n_estimators=200, max_depth=None, min_leaf=3):
    results, fitted = {}, {}
    t0 = time.time()
    lr = LinearRegression().fit(X_tr, y_tr)
    results["Linear Regression"] = scores(y_te, lr.predict(X_te))
    results["Linear Regression"]["train_seconds"] = round(time.time() - t0, 1)
    fitted["lr"] = lr

    t0 = time.time()
    rf = RandomForestRegressor(n_estimators=n_estimators, min_samples_leaf=min_leaf, max_depth=max_depth, n_jobs=-1,
                               random_state=seed).fit(X_tr, y_tr)
    results["Random Forest"] = scores(y_te, rf.predict(X_te))
    results["Random Forest"]["train_seconds"] = round(time.time() - t0, 1)
    fitted["rf"] = rf
    return results, fitted


def train_demand(data: dict, out_dir=MODELS_DIR, n_estimators=200):
    df = build_demand_features(data["demand"], data["weather"], data["depots"])
    df = df.dropna(subset=["target", "lag_28", "roll_28", "roll_std_7"])
    train, test = _split(df)
    X_tr, X_te = demand_matrix(train), demand_matrix(test)
    X_te = X_te.reindex(columns=X_tr.columns, fill_value=0)
    y_tr, y_te = train["target"], test["target"]

    results = {"Naive (yesterday)": scores(y_te, test["naive_pred"]),
               "Moving Average (7d)": scores(y_te, test["ma7_pred"])}
    # depth cap keeps the saved demand model small (~18 MB) with negligible accuracy loss
    ml, fitted = _fit_eval(X_tr, y_tr, X_te, y_te, n_estimators=n_estimators, max_depth=16, min_leaf=5)
    results.update(ml)

    rf = fitted["rf"]
    importance = (pd.Series(rf.feature_importances_, index=X_tr.columns)
                    .sort_values(ascending=False).head(15).round(4).to_dict())
    joblib.dump({"model": rf, "columns": list(X_tr.columns)}, out_dir / "demand_rf.pkl", compress=3)
    joblib.dump({"model": fitted["lr"], "columns": list(X_tr.columns)}, out_dir / "demand_lr.pkl")

    # save test-period predictions for the dashboard
    pred = test[["date", "depot_id", "item_id", "consumption", "target", "naive_pred", "ma7_pred"]].copy()
    pred["lr_pred"] = fitted["lr"].predict(X_te)
    pred["rf_pred"] = rf.predict(X_te)
    pred["target_date"] = pred["date"] + pd.Timedelta(days=7)
    pred.to_csv(out_dir / "demand_test_predictions.csv", index=False)

    return {"task": "Demand forecasting (7 days ahead)", "target": "consumption",
            "train_rows": int(len(train)), "test_rows": int(len(test)),
            "train_period": f"{train['date'].min().date()} to {train['date'].max().date()}",
            "test_period": f"{test['date'].min().date()} to {test['date'].max().date()}",
            "results": results, "rf_feature_importance": importance}


def train_eta(data: dict, out_dir=MODELS_DIR, n_estimators=200):
    df = build_eta_features(data["shipments"], data["weather"])
    train, test = _split(df)
    # baseline 2: mean actual hours per depot+mode, learned on train only
    grp_mean = train.groupby(["to_depot", "transport_mode"])["actual_hours"].mean()
    test = test.copy()
    test["mean_pred"] = [grp_mean.get((d, m), train["actual_hours"].mean())
                         for d, m in zip(test["to_depot"], test["transport_mode"])]

    X_tr, X_te = eta_matrix(train), eta_matrix(test)
    X_te = X_te.reindex(columns=X_tr.columns, fill_value=0)
    y_tr, y_te = train["target"], test["target"]

    results = {"Planned hours (as given)": scores(y_te, test["planned_pred"]),
               "Mean per depot+mode": scores(y_te, test["mean_pred"])}
    ml, fitted = _fit_eval(X_tr, y_tr, X_te, y_te, n_estimators=n_estimators)
    results.update(ml)

    rf = fitted["rf"]
    importance = (pd.Series(rf.feature_importances_, index=X_tr.columns)
                    .sort_values(ascending=False).head(15).round(4).to_dict())
    joblib.dump({"model": rf, "columns": list(X_tr.columns)}, out_dir / "eta_rf.pkl", compress=3)
    joblib.dump({"model": fitted["lr"], "columns": list(X_tr.columns)}, out_dir / "eta_lr.pkl")
    grp_mean.rename("mean_hours").reset_index().to_csv(out_dir / "eta_group_means.csv", index=False)

    pred = test[["shipment_id", "date", "to_depot", "transport_mode", "distance_km", "terrain",
                 "planned_hours", "actual_hours", "mean_pred"]].copy()
    pred["lr_pred"] = fitted["lr"].predict(X_te)
    pred["rf_pred"] = rf.predict(X_te)
    pred.to_csv(out_dir / "eta_test_predictions.csv", index=False)

    return {"task": "Delivery-time estimation", "target": "actual_hours",
            "train_rows": int(len(train)), "test_rows": int(len(test)),
            "train_period": f"{train['date'].min().date()} to {train['date'].max().date()}",
            "test_period": f"{test['date'].min().date()} to {test['date'].max().date()}",
            "results": results, "rf_feature_importance": importance}


def predict_demand(features_df: pd.DataFrame, which="rf", models_dir=MODELS_DIR) -> np.ndarray:
    bundle = joblib.load(models_dir / f"demand_{which}.pkl")
    X = demand_matrix(features_df).reindex(columns=bundle["columns"], fill_value=0)
    return bundle["model"].predict(X)


def predict_eta(rows: pd.DataFrame, which="rf", models_dir=MODELS_DIR) -> np.ndarray:
    bundle = joblib.load(models_dir / f"eta_{which}.pkl")
    X = eta_matrix(rows).reindex(columns=bundle["columns"], fill_value=0)
    return bundle["model"].predict(X)


def run(out_dir=MODELS_DIR, n_estimators=200, verbose=True) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    data = load_processed()
    metrics = {"demand": train_demand(data, out_dir, n_estimators),
               "eta": train_eta(data, out_dir, n_estimators),
               "split": "chronological", "test_start": TEST_START, "seed": RANDOM_SEED}
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    if verbose:
        for task in ("demand", "eta"):
            print(f"\n{metrics[task]['task']}  (test rows: {metrics[task]['test_rows']:,})")
            print(pd.DataFrame(metrics[task]["results"]).T.to_string())
    return metrics


if __name__ == "__main__":
    run()
