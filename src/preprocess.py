"""Schema validation and cleaning for the five raw tables.

Run:  python -m src.preprocess
"""
import pandas as pd

from .config import PROCESSED_DIR, RAW_DIR

SCHEMAS = {
    "depots": ["depot_id", "name", "terrain", "altitude_m", "lat", "lon", "lead_time_days", "hub"],
    "items": ["item_id", "name", "unit", "safety_stock_days"],
    "weather": ["date", "depot_id", "temp_c", "rainfall_mm", "snowfall_cm", "visibility_km", "road_closed"],
    "demand": ["date", "depot_id", "item_id", "consumption", "opening_stock", "received", "closing_stock"],
    "shipments": ["shipment_id", "date", "from_hub", "to_depot", "distance_km", "terrain",
                  "transport_mode", "load_tonnes", "planned_hours", "actual_hours"],
}


def validate_schema(df: pd.DataFrame, table: str) -> list[str]:
    """Return a list of problems (empty list = valid)."""
    problems = []
    missing = [c for c in SCHEMAS[table] if c not in df.columns]
    if missing:
        problems.append(f"{table}: missing columns {missing}")
    if "date" in df.columns:
        bad = pd.to_datetime(df["date"], errors="coerce").isna().sum()
        if bad:
            problems.append(f"{table}: {bad} unparseable dates")
    if df.empty:
        problems.append(f"{table}: no rows")
    return problems


def load_raw(raw_dir=RAW_DIR) -> dict[str, pd.DataFrame]:
    return {t: pd.read_csv(raw_dir / f"{t}.csv") for t in SCHEMAS}


def clean_demand(demand: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    log = {}
    df = demand.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    log["unparseable_dates"] = int(df["date"].isna().sum())
    df = df.dropna(subset=["date"])

    before = len(df)
    df = df.drop_duplicates(subset=["date", "depot_id", "item_id"], keep="first")
    log["duplicates_removed"] = before - len(df)

    # unit error: fuel values 1000x too small (kilolitres instead of litres)
    fuel = df["item_id"] == "I02"
    median_fuel = df.loc[fuel, "consumption"].median()
    unit_err = fuel & (df["consumption"] < median_fuel / 100)
    df.loc[unit_err, "consumption"] *= 1000
    log["unit_errors_fixed"] = int(unit_err.sum())

    # negative stock is a sign typo
    neg = df["closing_stock"] < 0
    df.loc[neg, "closing_stock"] = df.loc[neg, "closing_stock"].abs()
    log["negative_stock_fixed"] = int(neg.sum())

    # missing consumption: interpolate within each depot-item series
    log["missing_consumption"] = int(df["consumption"].isna().sum())
    df = df.sort_values(["depot_id", "item_id", "date"])
    df["consumption"] = (df.groupby(["depot_id", "item_id"])["consumption"]
                           .transform(lambda s: s.interpolate(limit_direction="both")))
    df = df.reset_index(drop=True)
    return df, log


def clean_shipments(ship: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    log = {}
    df = ship.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["transport_mode"] = df["transport_mode"].str.strip().str.lower()
    log["mode_case_fixed"] = int((ship["transport_mode"] != df["transport_mode"]).sum())
    before = len(df)
    df = df.dropna(subset=["actual_hours", "date"])
    log["rows_dropped_missing_target"] = before - len(df)
    df = df.drop_duplicates(subset=["shipment_id"])
    return df.reset_index(drop=True), log


def clean_weather(wx: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    log = {}
    df = wx.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    log["missing_visibility"] = int(df["visibility_km"].isna().sum())
    df = df.sort_values(["depot_id", "date"])
    df["visibility_km"] = (df.groupby("depot_id")["visibility_km"]
                             .transform(lambda s: s.interpolate(limit_direction="both")))
    df["road_closed"] = df["road_closed"].fillna(0).astype(int)
    return df.reset_index(drop=True), log


def run(raw_dir=RAW_DIR, out_dir=PROCESSED_DIR, verbose=True) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = load_raw(raw_dir)
    problems = sum((validate_schema(df, t) for t, df in raw.items()), [])
    if problems:
        raise ValueError("Schema problems: " + "; ".join(problems))

    demand, log_d = clean_demand(raw["demand"])
    shipments, log_s = clean_shipments(raw["shipments"])
    weather, log_w = clean_weather(raw["weather"])

    raw["depots"].to_csv(out_dir / "depots.csv", index=False)
    raw["items"].to_csv(out_dir / "items.csv", index=False)
    demand.to_csv(out_dir / "demand.csv", index=False)
    shipments.to_csv(out_dir / "shipments.csv", index=False)
    weather.to_csv(out_dir / "weather.csv", index=False)

    log = {"demand": log_d, "shipments": log_s, "weather": log_w,
           "rows": {"demand": len(demand), "shipments": len(shipments), "weather": len(weather)}}
    if verbose:
        print("cleaning log:", log)
    return log


if __name__ == "__main__":
    run()
