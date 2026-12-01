import pandas as pd
import plotly.express as px
import streamlit as st

import theme
from common import STATUS_COLORS, footer, load_data, require_data, setup
from src.inventory import inventory_status

setup("Depot Stock Status", "inventory")
require_data()
data = load_data()
demand, depots, items = data["demand"], data["depots"], data["items"]

st.sidebar.header("Thresholds (configurable)")
latest = demand["date"].max().date()
as_of = st.sidebar.date_input("As of date", latest, min_value=demand["date"].min().date(), max_value=latest)
amber = st.sidebar.slider("Amber multiplier (× reorder point)", 1.1, 3.0, 1.5, 0.1)
use_lead = st.sidebar.checkbox("Override lead time for all depots")
lead = st.sidebar.slider("Lead time (days)", 1, 14, 5) if use_lead else None
use_safe = st.sidebar.checkbox("Override safety-stock days for all items")
safe = st.sidebar.slider("Safety stock (days)", 0, 30, 10) if use_safe else None
depot_filter = st.sidebar.multiselect("Depots", depots["name"], default=list(depots["name"]))

inv = inventory_status(demand, depots, items, as_of=pd.Timestamp(as_of), amber_multiplier=amber,
                       lead_time_override=lead, safety_days_override=safe)
inv = inv[inv["depot"].isin(depot_filter)]

counts = inv["status"].value_counts()
theme.section_header("STOCK STATUS", f"{len(inv)} depot-item lines as of {as_of}")
theme.kpi_row(
    theme.kpi_card("Red · below reorder point", int(counts.get("Red", 0)), "reorder now", status="Red",
                   pulse=bool(counts.get("Red", 0))),
    theme.kpi_card("Amber · approaching", int(counts.get("Amber", 0)), f"< {amber:.1f} × reorder point", status="Amber"),
    theme.kpi_card("Green · adequate", int(counts.get("Green", 0)), "no action", status="Green"),
)

st.markdown("""
**Rules:** days of cover = stock ÷ forecast daily demand · reorder point = forecast daily demand × lead time + safety stock ·
**Red** below reorder point · **Amber** below amber multiplier × reorder point · **Green** otherwise.
""")


show = inv[["status", "depot", "item", "closing_stock", "unit", "forecast_daily", "days_of_cover",
            "lead_time_days", "safety_stock_days", "reorder_point", "shortfall"]]
theme.section_header("ALERT REGISTER", "Every depot-item line, most urgent first")
st.dataframe(theme.style_status(show, "status", STATUS_COLORS), hide_index=True, width='stretch', height=420,
             column_config={"days_of_cover": st.column_config.NumberColumn("days of cover", format="%.1f"),
                            "forecast_daily": st.column_config.NumberColumn("forecast/day", format="%.0f"),
                            "closing_stock": st.column_config.NumberColumn("stock", format="%.0f"),
                            "reorder_point": st.column_config.NumberColumn("reorder point", format="%.0f"),
                            "shortfall": st.column_config.NumberColumn("shortfall", format="%.0f")})

theme.section_header("DAYS OF COVER", "Days of cover by item and depot")
fig = px.bar(inv.sort_values("days_of_cover"), x="days_of_cover", y="item", color="status", facet_col="depot",
             facet_col_wrap=4, orientation="h", color_discrete_map=STATUS_COLORS,
             category_orders={"status": ["Red", "Amber", "Green"]})
fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1].replace("Depot ", "")[:22]))
fig.update_layout(height=520, margin=dict(t=30, b=10), legend=dict(orientation="h", y=1.1, x=0))
fig.update_xaxes(matches=None, showticklabels=True, title_text="")
theme.chart(fig)

st.download_button("Download alert table (CSV)", inv.to_csv(index=False).encode(),
                   file_name=f"inventory_alerts_{as_of}.csv", mime="text/csv")
footer()
