"""Rule-based inventory status.

days_of_cover = closing_stock / forecast_daily_demand
reorder_point = forecast_daily_demand * lead_time_days + safety_stock
               where safety_stock = forecast_daily_demand * safety_stock_days
status: Red   if stock < reorder_point
        Amber if stock < amber_multiplier * reorder_point
        Green otherwise
"""
import numpy as np
import pandas as pd

STATUS_ORDER = {"Red": 0, "Amber": 1, "Green": 2}


def latest_stock(demand: pd.DataFrame, as_of=None) -> pd.DataFrame:
    """Closing stock for each depot-item on the latest date (or `as_of`)."""
    df = demand if as_of is None else demand[demand["date"] <= pd.Timestamp(as_of)]
    idx = df.groupby(["depot_id", "item_id"])["date"].idxmax()
    return df.loc[idx, ["depot_id", "item_id", "date", "closing_stock"]].reset_index(drop=True)


def forecast_daily_demand(demand: pd.DataFrame, as_of=None, window=7) -> pd.DataFrame:
    """Simple forward estimate: mean of the last `window` days per depot-item.
    The dashboard can swap this for the Random Forest forecast."""
    df = demand if as_of is None else demand[demand["date"] <= pd.Timestamp(as_of)]
    df = df.sort_values("date")
    est = (df.groupby(["depot_id", "item_id"])["consumption"]
             .apply(lambda s: s.tail(window).mean()).rename("forecast_daily").reset_index())
    return est


def inventory_status(demand, depots, items, as_of=None, amber_multiplier=1.5,
                     lead_time_override=None, safety_days_override=None,
                     forecast=None) -> pd.DataFrame:
    stock = latest_stock(demand, as_of)
    fc = forecast if forecast is not None else forecast_daily_demand(demand, as_of)
    df = stock.merge(fc, on=["depot_id", "item_id"], how="left")
    df = df.merge(depots[["depot_id", "name", "terrain", "lead_time_days"]], on="depot_id")
    df = df.merge(items[["item_id", "name", "unit", "safety_stock_days"]], on="item_id",
                  suffixes=("_depot", "_item"))
    if lead_time_override is not None:
        df["lead_time_days"] = lead_time_override
    if safety_days_override is not None:
        df["safety_stock_days"] = safety_days_override

    df["forecast_daily"] = df["forecast_daily"].clip(lower=1e-6)
    df["days_of_cover"] = df["closing_stock"] / df["forecast_daily"]
    df["safety_stock"] = df["forecast_daily"] * df["safety_stock_days"]
    df["reorder_point"] = df["forecast_daily"] * df["lead_time_days"] + df["safety_stock"]
    df["status"] = np.select(
        [df["closing_stock"] < df["reorder_point"],
         df["closing_stock"] < amber_multiplier * df["reorder_point"]],
        ["Red", "Amber"], default="Green")
    df["shortfall"] = (df["reorder_point"] - df["closing_stock"]).clip(lower=0)
    df["_o"] = df["status"].map(STATUS_ORDER)
    cols = ["depot_id", "name_depot", "terrain", "item_id", "name_item", "unit", "date",
            "closing_stock", "forecast_daily", "days_of_cover", "lead_time_days",
            "safety_stock_days", "reorder_point", "shortfall", "status"]
    out = (df.sort_values(["_o", "days_of_cover"])[cols]
             .rename(columns={"name_depot": "depot", "name_item": "item"})
             .reset_index(drop=True))
    num = out.select_dtypes("number").columns
    out[num] = out[num].round(1)
    return out
