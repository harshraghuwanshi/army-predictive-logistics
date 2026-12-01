import pandas as pd
import plotly.express as px
import streamlit as st

import theme
from common import (STATUS_COLORS, footer, load_data, load_metrics, require_data, setup)
from src.inventory import inventory_status
from src.risk import risk_on

setup("Command Overview", "home", header=False)
require_data()
data = load_data()
metrics = load_metrics()
demand, depots, items, weather = data["demand"], data["depots"], data["items"], data["weather"]

latest = demand["date"].max()
theme.hero_banner([f"AS OF {latest.date():%d %b %Y}".upper(), f"{len(depots)} FICTIONAL FORWARD DEPOTS",
                   f"{len(items)} SUPPLY CATEGORIES"])

inv = inventory_status(demand, depots, items)
risk = risk_on(weather, depots, latest)
dm = metrics["demand"]["results"]
em = metrics["eta"]["results"]

n_red, n_amber = int((inv["status"] == "Red").sum()), int((inv["status"] == "Amber").sum())
n_high, n_med = int((risk["risk_level"] == "High").sum()), int((risk["risk_level"] == "Medium").sum())
improve = 100 * (1 - dm["Random Forest"]["MAE"] / dm["Moving Average (7d)"]["MAE"])
improve_eta = 100 * (1 - em["Random Forest"]["MAE"] / em["Planned hours (as given)"]["MAE"])

theme.section_header("SITREP", f"Status as of {latest.date()} across {len(depots)} fictional forward depots "
                               f"and {len(items)} supply categories.")
theme.kpi_row(
    theme.kpi_card("Red stock alerts", n_red, f"{n_amber} amber",
                   status="Red" if n_red else ("Amber" if n_amber else "Green")),
    theme.kpi_card("High-risk routes today", n_high, f"{n_med} medium",
                   status="Red" if n_high else ("Amber" if n_med else "Green"),
                   badge="HIGH RISK" if n_high else ("MEDIUM" if n_med else "CLEAR")),
    theme.kpi_card("Demand forecast MAE (RF)", f"{dm['Random Forest']['MAE']:.0f} units",
                   f"{improve:.0f}% better than moving average", status="info", badge="MODEL"),
    theme.kpi_card("Delivery-time MAE (RF)", f"{em['Random Forest']['MAE']:.1f} h",
                   f"{improve_eta:.0f}% better than plan", status="info", badge="MODEL"),
)

left, right = st.columns([1.2, 1])
with left:
    theme.section_header("STOCK STATUS", "Stock status by depot (items per status)")
    pivot = (inv.groupby(["depot", "status"]).size().unstack(fill_value=0)
               .reindex(columns=["Red", "Amber", "Green"], fill_value=0).reset_index())
    fig = px.bar(pivot, x="depot", y=["Red", "Amber", "Green"], barmode="stack",
                 color_discrete_map=STATUS_COLORS, labels={"value": "items", "variable": "status"})
    fig.update_layout(height=360, margin=dict(t=10, b=10), xaxis_tickangle=-25, xaxis_title="",
                      legend=dict(orientation="h", y=1.08, x=0, title_text=""))
    fig.update_xaxes(tickfont=dict(family=theme.FONT_UI, size=12, color=theme.TEXT))
    theme.chart(fig)
with right:
    theme.section_header("PRIORITY ITEMS", "Most urgent items (Red first)")
    urgent = inv[inv["status"] != "Green"].head(8)[["depot", "item", "days_of_cover", "status"]]
    if urgent.empty:
        st.success("No red or amber items right now.")
    else:
        st.dataframe(theme.style_status(urgent, "status", STATUS_COLORS), hide_index=True, width='stretch',
                     height=360,
                     column_config={"days_of_cover": st.column_config.NumberColumn("days of cover", format="%.1f")})

theme.section_header("CONSUMPTION TREND", "Total daily consumption, last 90 days (log scale)")
recent = demand[demand["date"] > latest - pd.Timedelta(days=90)]
tot = recent.merge(items[["item_id", "name"]], on="item_id").groupby(["date", "name"])["consumption"].sum().reset_index()
fig2 = px.line(tot, x="date", y="consumption", color="name", labels={"name": "item"}, log_y=True)
fig2.update_layout(height=320, margin=dict(t=10, b=10), xaxis_title="",
                   legend=dict(orientation="h", y=1.12, x=0, title_text=""))
theme.chart(fig2)

with st.expander("About this prototype"):
    st.markdown("""
**Indian Army Predictive Logistics and Forward Supply Chain Management System** — Minor Project,
B.Tech. CSE (Data Science), Oriental Institute of Science & Technology, Bhopal.

Pipeline: synthetic data → validation & cleaning → feature engineering → demand forecasting and
delivery-time models (baselines, Linear Regression, Random Forest, chronological split) →
rule-based inventory alerts and route risk → this dashboard.

Use the pages in the sidebar: **Demand Intel**, **Depot Stock Status**, **Convoy Routes & ETA**,
**Model Debrief**, **Data Intake**.
""")
footer()
