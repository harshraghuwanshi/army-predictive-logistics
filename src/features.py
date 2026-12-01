"""Feature engineering for both prediction tasks.

Lags and rolling means are computed per depot-item series, sorted by date,
and shifted by one day so no row can see its own target (no leakage).
"""
import pandas as pd

from .config import FORECAST_HORIZON_DAYS, PROCESSED_DIR

DEMAND_NUMERIC = ["lag_1", "lag_7", "lag_14", "lag_28", "roll_7", "roll_28", "roll_std_7",
                  "dow", "month", "doy_sin", "doy_cos", "altitude_m", "temp_c", "rainfall_mm",
                  "snowfall_cm", "road_closed", "is_winter", "is_summer", "is_monsoon"]
DEMAND_CATEGORICAL = ["terrain", "item_id", "depot_id"]

ETA_NUMERIC = ["distance_km", "load_tonnes", "snowfall_cm", "rainfall_mm", "visibility_km",
               "road_closed", "month", "planned_hours"]
ETA_CATEGORICAL = ["terrain", "transport_mode"]


def load_processed(proc_dir=PROCESSED_DIR) -> dict[str, pd.DataFrame]:
    out = {}
    for t in ["depots", "items", "weather", "demand", "shipments"]:
        df = pd.read_csv(proc_dir / f"{t}.csv")
        if "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"])
        out[t] = df
    return out


def _calendar(df: pd.DataFrame) -> pd.DataFrame:
    import numpy as np
    df["dow"] = df["date"].dt.dayofweek
    df["month"] = df["date"].dt.month
    doy = df["date"].dt.dayofyear
    df["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    df["is_winter"] = df["month"].isin([11, 12, 1, 2]).astype(int)
    df["is_summer"] = df["month"].isin([4, 5, 6]).astype(int)
    df["is_monsoon"] = df["month"].isin([7, 8, 9]).astype(int)
    return df


def build_demand_features(demand, weather, depots, horizon=FORECAST_HORIZON_DAYS) -> pd.DataFrame:
    """One row per depot-item-day with lag features and the target
    `target` = consumption `horizon` days ahead (default 7)."""
    df = demand.merge(weather, on=["date", "depot_id"], how="left")
    df = df.merge(depots[["depot_id", "terrain", "altitude_m"]], on="depot_id", how="left")
    df = df.sort_values(["depot_id", "item_id", "date"]).reset_index(drop=True)
    g = df.groupby(["depot_id", "item_id"])["consumption"]
    df["lag_1"] = g.shift(1)
    df["lag_7"] = g.shift(7)
    df["lag_14"] = g.shift(14)
    df["lag_28"] = g.shift(28)
    df["roll_7"] = g.transform(lambda s: s.shift(1).rolling(7).mean())
    df["roll_28"] = g.transform(lambda s: s.shift(1).rolling(28).mean())
    df["roll_std_7"] = g.transform(lambda s: s.shift(1).rolling(7).std())
    df["target"] = g.shift(-horizon)
    df["naive_pred"] = df["lag_1"]           # baseline 1: yesterday's value
    df["ma7_pred"] = df["roll_7"]            # baseline 2: 7-day moving average
    df = _calendar(df)
    return df


def build_eta_features(shipments, weather) -> pd.DataFrame:
    df = shipments.merge(weather, left_on=["date", "to_depot"], right_on=["date", "depot_id"], how="left")
    df["month"] = df["date"].dt.month
    df["target"] = df["actual_hours"]
    df["planned_pred"] = df["planned_hours"]  # baseline 1: the plan
    # baseline 2: historical mean hours for that depot + mode (train period only, set later)
    return df


def demand_matrix(df: pd.DataFrame):
    X = pd.get_dummies(df[DEMAND_NUMERIC + DEMAND_CATEGORICAL], columns=DEMAND_CATEGORICAL, dtype=int)
    return X


def eta_matrix(df: pd.DataFrame):
    X = pd.get_dummies(df[ETA_NUMERIC + ETA_CATEGORICAL], columns=ETA_CATEGORICAL, dtype=int)
    return X
