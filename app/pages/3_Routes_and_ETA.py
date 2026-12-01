import pandas as pd
import streamlit as st

import theme
from common import RISK_COLORS, footer, load_data, require_data, setup
from src.models import predict_eta
from src.risk import risk_on

setup("Convoy Routes & ETA", "routes")
require_data()
data = load_data()
depots, weather, shipments = data["depots"], data["weather"], data["shipments"]

HUBS = {"Hub North": (31.6, 75.9), "Hub West": (26.3, 73.0), "Hub East": (26.2, 92.9)}

latest = weather["date"].max().date()
day = st.sidebar.date_input("Risk date", latest, min_value=weather["date"].min().date(), max_value=latest)
risk = risk_on(weather, depots, pd.Timestamp(day))

theme.section_header("ROUTE RISK", f"Route risk on {day}", radar=True)
st.caption("Score = road closed 40 · snow > 10 cm 25 · rain > 50 mm 15 · visibility < 2 km 10 · "
           "terrain (mountain 10, hilly/desert 5). Low < 30, Medium 30–59, High ≥ 60. "
           "All locations are fictional.")
theme.render(theme.map_legend())

left, right = st.columns([1.3, 1])
with left:
    try:
        import folium
        from streamlit_folium import st_folium

        m = folium.Map(location=[28.5, 82.0], zoom_start=5, tiles="OpenStreetMap")  # darkened via CSS in theme.style_folium_map
        theme.style_folium_map(m)
        for hub, (la, lo) in HUBS.items():
            folium.Marker([la, lo], tooltip=hub, icon=theme.hub_marker()).add_to(m)
        for _, r in risk.iterrows():
            color = RISK_COLORS[r.risk_level]
            hla, hlo = HUBS[r.hub]
            folium.PolyLine([(hla, hlo), (r.lat, r.lon)], color=color, opacity=0.85,
                            **theme.route_line_style(r.risk_level),
                            tooltip=f"{r.hub} → {r['name']}: {r.risk_level} ({r.risk_score})").add_to(m)
            folium.Marker([r.lat, r.lon], icon=theme.depot_marker(r.risk_level),
                          tooltip=f"{r['name']}: {r.risk_level} ({r.risk_score})",
                          popup=f"<b>{r['name']}</b><br>Risk {r.risk_score} ({r.risk_level})<br>{r.reasons}").add_to(m)
        m.fit_bounds([[24.5, 69.5], [36.0, 95.5]])
        st_folium(m, height=460, use_container_width=True, returned_objects=[])
    except ImportError:
        st.info("Install folium and streamlit-folium for the route map. Showing points only.")
        st.map(risk.rename(columns={"lat": "latitude", "lon": "longitude"})[["latitude", "longitude"]])
with right:
    tbl = risk[["name", "terrain", "risk_score", "risk_level", "reasons"]].rename(columns={"name": "depot"})
    st.dataframe(theme.style_status(tbl, "risk_level", RISK_COLORS),
                 hide_index=True, width='stretch', height=460)

theme.chevron_divider()
theme.section_header("ETA ESTIMATOR", "Delivery-time estimator")
st.caption("Pick a route and conditions; the Random Forest model predicts transit hours.")
wx_day = weather[weather["date"] == pd.Timestamp(day)].set_index("depot_id")

with st.form("eta"):
    c1, c2, c3 = st.columns(3)
    dep = c1.selectbox("Destination depot", depots["depot_id"], format_func=dict(zip(depots.depot_id, depots.name)).get)
    mode = c2.selectbox("Transport mode", ["truck", "air", "mule"])
    load = c3.slider("Load (tonnes)", 0.1, 12.0, 4.0, 0.1)
    drow = depots.set_index("depot_id").loc[dep]
    default_dist = float(shipments[shipments.to_depot == dep]["distance_km"].median())
    w = wx_day.loc[dep] if dep in wx_day.index else None
    c4, c5, c6, c7 = st.columns(4)
    dist = c4.number_input("Distance (km)", 10.0, 1000.0, round(default_dist, 0), 5.0)
    snow = c5.slider("Snowfall (cm)", 0.0, 60.0, float(w.snowfall_cm) if w is not None else 0.0)
    rain = c6.slider("Rainfall (mm)", 0.0, 200.0, float(w.rainfall_mm) if w is not None else 0.0)
    vis = c7.slider("Visibility (km)", 0.3, 15.0, float(w.visibility_km) if w is not None else 10.0)
    closed = st.checkbox("Road closed", value=bool(w.road_closed) if w is not None else False)
    go = st.form_submit_button("Estimate delivery time", type="primary")

if go:
    speed = {"truck": 38.0, "air": 210.0, "mule": 4.5}[mode]
    terrain_f = {"plain": 1.0, "hilly": 1.35, "mountain": 1.9, "desert": 1.2}[drow.terrain]
    planned = dist / speed * (terrain_f if mode != "air" else 1) + 1.5
    row = pd.DataFrame([{"distance_km": dist, "load_tonnes": load, "snowfall_cm": snow, "rainfall_mm": rain,
                         "visibility_km": vis, "road_closed": int(closed), "month": pd.Timestamp(day).month,
                         "planned_hours": planned, "terrain": drow.terrain, "transport_mode": mode}])
    rf = float(predict_eta(row, "rf")[0])
    lr = float(predict_eta(row, "lr")[0])
    delayed = rf > 1.3 * planned
    theme.kpi_row(
        theme.kpi_card("Random Forest estimate", f"{rf:.1f} h", f"{rf - planned:+.1f} h vs plan",
                       status="Red" if delayed else "Green", badge="DELAY" if delayed else "ON PLAN"),
        theme.kpi_card("Linear Regression estimate", f"{lr:.1f} h", "comparison model", status="info", badge="MODEL"),
        theme.kpi_card("Planned (distance/speed)", f"{planned:.1f} h", "baseline plan", status="info", badge="PLAN"),
    )
    if rf > 1.3 * planned:
        st.warning("Significant delay expected under these conditions. Consider an alternative mode or date.")
    else:
        st.success("Delivery expected close to plan.")

theme.section_header("CONVOY LOG", "Recent shipments to this depot")
recent = shipments[shipments.to_depot == dep].sort_values("date", ascending=False).head(10)
st.dataframe(recent[["shipment_id", "date", "transport_mode", "distance_km", "load_tonnes", "planned_hours", "actual_hours"]],
             hide_index=True, width='stretch',
             column_config={"date": st.column_config.DateColumn(format="DD MMM YYYY")})
footer()
