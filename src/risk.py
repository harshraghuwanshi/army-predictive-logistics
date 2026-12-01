"""Rule-based route disruption risk score (0-100) per depot per day.

All weights live in WEIGHTS so they are easy to explain and change.
"""
import numpy as np
import pandas as pd

WEIGHTS = {
    "road_closed": 40,        # road_closed == 1
    "heavy_snow": 25,         # snowfall_cm > 10
    "heavy_rain": 15,         # rainfall_mm > 50
    "low_visibility": 10,     # visibility_km < 2
    "terrain": {"mountain": 10, "hilly": 5, "desert": 5, "plain": 0},
}
THRESHOLDS = {"heavy_snow_cm": 10, "heavy_rain_mm": 50, "low_visibility_km": 2}


def risk_level(score) -> str:
    return "High" if score >= 60 else "Medium" if score >= 30 else "Low"


def route_risk(weather: pd.DataFrame, depots: pd.DataFrame, weights=WEIGHTS,
               thresholds=THRESHOLDS) -> pd.DataFrame:
    df = weather.merge(depots[["depot_id", "name", "terrain", "lat", "lon", "hub"]], on="depot_id")
    score = (weights["road_closed"] * (df["road_closed"] == 1)
             + weights["heavy_snow"] * (df["snowfall_cm"] > thresholds["heavy_snow_cm"])
             + weights["heavy_rain"] * (df["rainfall_mm"] > thresholds["heavy_rain_mm"])
             + weights["low_visibility"] * (df["visibility_km"] < thresholds["low_visibility_km"])
             + df["terrain"].map(weights["terrain"]))
    df["risk_score"] = np.clip(score, 0, 100).astype(int)
    df["risk_level"] = df["risk_score"].map(risk_level)
    reasons = []
    for _, r in df.iterrows():
        why = []
        if r.road_closed == 1:
            why.append("road closed")
        if r.snowfall_cm > thresholds["heavy_snow_cm"]:
            why.append(f"snow {r.snowfall_cm:.0f} cm")
        if r.rainfall_mm > thresholds["heavy_rain_mm"]:
            why.append(f"rain {r.rainfall_mm:.0f} mm")
        if r.visibility_km < thresholds["low_visibility_km"]:
            why.append(f"visibility {r.visibility_km:.1f} km")
        if weights["terrain"].get(r.terrain, 0):
            why.append(f"{r.terrain} terrain")
        reasons.append(", ".join(why) if why else "clear")
    df["reasons"] = reasons
    return df


def risk_on(weather, depots, as_of) -> pd.DataFrame:
    day = weather[weather["date"] == pd.Timestamp(as_of)]
    return route_risk(day, depots).sort_values("risk_score", ascending=False).reset_index(drop=True)
