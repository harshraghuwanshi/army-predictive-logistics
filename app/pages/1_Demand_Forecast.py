import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import theme
from common import (depot_label_map, footer, item_label_map, load_data, load_metrics,
                    load_predictions, require_data, setup)
from src.models import scores

setup("Demand Intel", "demand")
require_data()
data = load_data()
pred = load_predictions("demand")
depots, items = data["depots"], data["items"]
dmap, imap = depot_label_map(depots), item_label_map(items)

st.sidebar.header("Filters")
depot = st.sidebar.selectbox("Depot", depots["depot_id"], format_func=dmap.get)
item = st.sidebar.selectbox("Item", items["item_id"], format_func=imap.get)
model = st.sidebar.radio("Model to show", ["Random Forest", "Linear Regression", "Moving Average (7d)", "Naive (yesterday)"])
col = {"Random Forest": "rf_pred", "Linear Regression": "lr_pred",
       "Moving Average (7d)": "ma7_pred", "Naive (yesterday)": "naive_pred"}[model]
window = st.sidebar.slider("Days shown (test year 2025)", 30, 365, 120, step=30)

sub = pred[(pred["depot_id"] == depot) & (pred["item_id"] == item)].sort_values("target_date")
sub = sub.tail(window)

theme.section_header(f"{dmap[depot]} · {imap[item]}",
                     "7-day-ahead forecast vs actual, test year 2025 "
                     "(the model never saw these dates during training).")

fig = go.Figure()
fig.add_trace(go.Scatter(x=sub["target_date"], y=sub["target"], name="Actual", mode="lines",
                         line=dict(color=theme.SAND, width=2.2)))
fig.add_trace(go.Scatter(x=sub["target_date"], y=sub[col], name=f"{model} forecast", mode="lines",
                         line=dict(color=theme.SAFFRON, width=2.2, dash="dot")))
if model != "Moving Average (7d)":
    fig.add_trace(go.Scatter(x=sub["target_date"], y=sub["ma7_pred"], name="Moving avg baseline",
                             mode="lines", line=dict(color=theme.MUTED, width=1.2, dash="dash")))
unit = items.set_index("item_id").loc[item, "unit"]
fig.update_layout(height=420, margin=dict(t=20, b=10), yaxis_title=f"consumption ({unit}/day)",
                  legend=dict(orientation="h", y=1.08), xaxis_title="")
theme.chart(fig)

s_model = scores(sub["target"], sub[col])
s_base = scores(sub["target"], sub["ma7_pred"])
theme.kpi_row(
    theme.kpi_card(f"{model} MAE (this series)", f"{s_model['MAE']:.1f} {unit}",
                   "lower is better", status="info", badge="SELECTED"),
    theme.kpi_card("Moving-average MAE", f"{s_base['MAE']:.1f} {unit}", "baseline", status="info", badge="BASELINE"),
    theme.kpi_card("R²", f"{s_model['R2']:.3f}", "share of variance explained", status="info", badge="FIT"),
)

theme.section_header("7-DAY OUTLOOK", "Next 7 days (from the last available date)")
last = pred[(pred["depot_id"] == depot) & (pred["item_id"] == item)].sort_values("date").tail(7)
tbl = last[["target_date", "rf_pred", "lr_pred", "ma7_pred", "target"]].rename(columns={
    "target_date": "date", "rf_pred": "Random Forest", "lr_pred": "Linear Regression",
    "ma7_pred": "Moving Avg", "target": "actual (if known)"}).round(1)
st.dataframe(tbl, hide_index=True, width='stretch',
             column_config={"date": st.column_config.DateColumn(format="DD MMM YYYY")})
st.caption("7-day total forecast (Random Forest): "
           f"**{last['rf_pred'].sum():,.0f} {unit}**")

with st.expander("How the forecast works"):
    st.markdown("""
Features per depot-item-day: consumption lags (1, 7, 14, 28 days), rolling mean and std, calendar
(day of week, month, seasonal sine/cosine), terrain, altitude and same-day weather. Lags are shifted so
no row can see its own target. Train = 2023–2024, test = 2025 (chronological split).
Full metrics are on the **Model Debrief** page.
""")
footer()
