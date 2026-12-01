"""Synthetic data generator.

Creates five CSV tables with realistic, documented patterns:
seasonality by terrain, weather-driven disruptions, weekly rhythm,
delivery times that depend on distance / terrain / weather, and a small
share of deliberate data-quality problems for the cleaning step.

Run:  python -m src.generate_data
"""
import numpy as np
import pandas as pd

from .config import (DEPOTS, END_DATE, ITEMS, RANDOM_SEED, RAW_DIR, START_DATE)


def _season_factor(month: int, terrain: str, item_id: str) -> float:
    """Multiplier on base demand for a given month / terrain / item."""
    winter = month in (11, 12, 1, 2)
    summer = month in (4, 5, 6)
    monsoon = month in (7, 8, 9)
    f = 1.0
    if terrain == "mountain":
        if item_id == "I02" and winter:      # fuel for heating
            f *= 2.6
        if item_id == "I04" and winter:      # winter clothing
            f *= 3.0
        if item_id == "I04" and summer:
            f *= 0.3
        if item_id == "I01" and winter:
            f *= 1.3
    elif terrain == "hilly":
        if item_id == "I02" and winter:
            f *= 1.6
        if item_id == "I04" and winter:
            f *= 1.8
        if item_id == "I03" and monsoon:     # more illness / injuries in monsoon
            f *= 1.5
        if item_id == "I05" and monsoon:     # vehicle wear on wet roads
            f *= 1.4
    elif terrain == "desert":
        if item_id == "I06" and summer:      # water in summer heat
            f *= 1.9
        if item_id == "I06" and winter:
            f *= 0.8
        if item_id == "I04":
            f *= 0.25
        if item_id == "I05" and summer:      # sand and heat wear on vehicles
            f *= 1.3
    else:  # plain
        if item_id == "I04":
            f *= 0.5
        if item_id == "I06" and summer:
            f *= 1.3
    return f


def generate_weather(rng, dates, depots):
    rows = []
    for _, d in depots.iterrows():
        for dt in dates:
            m = dt.month
            doy = dt.dayofyear
            # temperature: annual sine, colder with altitude
            base_temp = 26 - 0.0065 * d.altitude_m
            temp = base_temp + 12 * np.sin(2 * np.pi * (doy - 110) / 365) + rng.normal(0, 2.5)
            # rainfall: monsoon peak, strongest in hilly / east
            monsoon_w = {"hilly": 1.4, "plain": 1.0, "mountain": 0.6, "desert": 0.25}[d.terrain]
            rain_mean = monsoon_w * (28 if m in (7, 8, 9) else 6 if m in (6, 10) else 1.5)
            rain = max(0.0, rng.gamma(1.2, rain_mean / 1.2)) if rng.random() < 0.55 else 0.0
            # snowfall: winter and altitude
            snow = 0.0
            if temp < 1 and d.altitude_m > 1500 and rng.random() < 0.5:
                snow = rng.gamma(2.0, 6.0)
            vis = max(0.3, 12 - 0.08 * rain - 0.35 * snow + rng.normal(0, 1.2))
            p_closed = 0.01 + 0.012 * snow + 0.004 * rain
            if d.terrain == "mountain":
                p_closed += 0.02
            road_closed = int(rng.random() < min(p_closed, 0.85))
            rows.append((dt, d.depot_id, round(temp, 1), round(rain, 1),
                         round(snow, 1), round(vis, 1), road_closed))
    return pd.DataFrame(rows, columns=["date", "depot_id", "temp_c", "rainfall_mm",
                                       "snowfall_cm", "visibility_km", "road_closed"])


def generate_demand(rng, dates, depots, items, weather):
    wx = weather.set_index(["date", "depot_id"])
    rows = []
    for _, d in depots.iterrows():
        strength = {"mountain": 1.1, "hilly": 1.0, "desert": 1.05, "plain": 1.25}[d.terrain]
        for _, it in items.iterrows():
            stock = it.base_demand * 25.0
            for dt in dates:
                sf = _season_factor(dt.month, d.terrain, it.item_id)
                dow = 1.0 + (0.08 if dt.dayofweek in (0, 1) else -0.06 if dt.dayofweek == 6 else 0.0)
                w = wx.loc[(dt, d.depot_id)]
                wx_f = 1.0
                if it.item_id == "I02" and w.temp_c < -5:
                    wx_f *= 1.25
                if it.item_id == "I06" and w.temp_c > 38:
                    wx_f *= 1.2
                mean = it.base_demand * strength * sf * dow * wx_f
                cons = max(0.0, rng.normal(mean, 0.10 * mean))
                # deliveries arrive roughly every lead_time days, sized to replenish
                received = 0.0
                if rng.random() < 1.0 / d.lead_time_days:
                    received = mean * d.lead_time_days * rng.uniform(0.8, 1.3)
                    if w.road_closed and rng.random() < 0.7:
                        received = 0.0  # shipment held back
                opening = stock
                stock = max(0.0, opening + received - cons)
                rows.append((dt, d.depot_id, it.item_id, round(cons, 1), round(opening, 1),
                             round(received, 1), round(stock, 1)))
    return pd.DataFrame(rows, columns=["date", "depot_id", "item_id", "consumption",
                                       "opening_stock", "received", "closing_stock"])


def generate_shipments(rng, dates, depots, weather, n=6000):
    wx = weather.set_index(["date", "depot_id"])
    dist = {"D01": 310, "D02": 265, "D03": 140, "D04": 220, "D05": 180, "D06": 240, "D07": 90, "D08": 160}
    terrain_f = {"plain": 1.0, "hilly": 1.35, "mountain": 1.9, "desert": 1.2}
    mode_speed = {"truck": 38.0, "air": 210.0, "mule": 4.5}
    rows = []
    for i in range(n):
        d = depots.iloc[rng.integers(len(depots))]
        dt = dates[rng.integers(len(dates))]
        if d.terrain == "mountain":
            mode = rng.choice(["truck", "air", "mule"], p=[0.6, 0.25, 0.15])
        elif d.terrain == "hilly":
            mode = rng.choice(["truck", "air", "mule"], p=[0.8, 0.1, 0.1])
        else:
            mode = rng.choice(["truck", "air"], p=[0.9, 0.1])
        distance = dist[d.depot_id] * rng.uniform(0.9, 1.1)
        load = rng.uniform(0.5, 12.0) if mode != "mule" else rng.uniform(0.1, 0.6)
        w = wx.loc[(dt, d.depot_id)]
        hours = distance / mode_speed[mode]
        if mode != "air":
            hours *= terrain_f[d.terrain]
            hours *= 1 + 0.035 * w.snowfall_cm + 0.006 * w.rainfall_mm
            if w.road_closed:
                hours *= rng.uniform(1.6, 2.8)
            hours *= 1 + 0.02 * load
        else:
            hours *= 1 + (0.6 if w.visibility_km < 2 else 0.0)
        hours += 1.5  # loading / unloading
        planned = distance / mode_speed[mode] * (terrain_f[d.terrain] if mode != "air" else 1) + 1.5
        actual = max(0.5, hours * rng.normal(1.0, 0.08))
        rows.append((f"S{i+1:05d}", dt, d.hub, d.depot_id, round(distance, 1), d.terrain, mode,
                     round(load, 2), round(planned, 2), round(actual, 2)))
    df = pd.DataFrame(rows, columns=["shipment_id", "date", "from_hub", "to_depot", "distance_km",
                                     "terrain", "transport_mode", "load_tonnes", "planned_hours",
                                     "actual_hours"])
    return df.sort_values("date").reset_index(drop=True)


def inject_quality_issues(rng, demand, shipments, weather):
    """Plant ~2-3% realistic problems so preprocessing has real work to do."""
    demand = demand.copy()
    n = len(demand)
    # missing consumption
    idx = rng.choice(n, int(0.015 * n), replace=False)
    demand.loc[idx, "consumption"] = np.nan
    # duplicated rows
    dup = demand.sample(int(0.01 * n), random_state=RANDOM_SEED)
    demand = pd.concat([demand, dup], ignore_index=True)
    # unit error: fuel recorded in kilolitres for a few rows
    fuel = demand.index[demand.item_id == "I02"]
    idx = rng.choice(fuel, int(0.005 * len(fuel)), replace=False)
    demand.loc[idx, "consumption"] = demand.loc[idx, "consumption"] / 1000
    # negative stock typo
    idx = rng.choice(len(demand), 40, replace=False)
    demand.loc[idx, "closing_stock"] = -demand.loc[idx, "closing_stock"]

    shipments = shipments.copy()
    idx = rng.choice(len(shipments), 60, replace=False)
    shipments.loc[idx, "actual_hours"] = np.nan
    idx = rng.choice(len(shipments), 15, replace=False)
    shipments.loc[idx, "transport_mode"] = shipments.loc[idx, "transport_mode"].str.upper()

    weather = weather.copy()
    idx = rng.choice(len(weather), 200, replace=False)
    weather.loc[idx, "visibility_km"] = np.nan
    return demand, shipments, weather


def generate_all(out_dir=RAW_DIR, seed=RANDOM_SEED, verbose=True):
    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    dates = pd.date_range(START_DATE, END_DATE, freq="D")

    depots = pd.DataFrame(DEPOTS, columns=["depot_id", "name", "terrain", "altitude_m", "lat",
                                           "lon", "lead_time_days", "hub"])
    items = pd.DataFrame(ITEMS, columns=["item_id", "name", "unit", "base_demand",
                                         "safety_stock_days"])
    weather = generate_weather(rng, dates, depots)
    demand = generate_demand(rng, dates, depots, items, weather)
    shipments = generate_shipments(rng, dates, depots, weather)
    demand, shipments, weather = inject_quality_issues(rng, demand, shipments, weather)

    # shuffle demand rows slightly so the file is not suspiciously tidy
    demand = demand.sample(frac=1.0, random_state=seed).sort_values(["date", "depot_id"]).reset_index(drop=True)

    depots.to_csv(out_dir / "depots.csv", index=False)
    items.drop(columns=["base_demand"]).to_csv(out_dir / "items.csv", index=False)
    weather.to_csv(out_dir / "weather.csv", index=False)
    demand.to_csv(out_dir / "demand.csv", index=False)
    shipments.to_csv(out_dir / "shipments.csv", index=False)
    if verbose:
        print(f"depots {len(depots)} | items {len(items)} | weather {len(weather):,} | "
              f"demand {len(demand):,} | shipments {len(shipments):,}  -> {out_dir}")
    return depots, items, weather, demand, shipments


if __name__ == "__main__":
    generate_all()
