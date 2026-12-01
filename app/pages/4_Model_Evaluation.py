import pandas as pd
import plotly.express as px
import streamlit as st

import theme
from common import footer, load_metrics, load_predictions, require_data, setup

setup("Model Debrief", "models")
require_data()
m = load_metrics()

task = st.radio("Task", ["demand", "eta"], horizontal=True,
                format_func=lambda t: m[t]["task"])
info = m[task]
st.markdown(f"**Split:** chronological · train {info['train_period']} ({info['train_rows']:,} rows) · "
            f"test {info['test_period']} ({info['test_rows']:,} rows). "
            "All metrics below are on the unseen test year.")

res = pd.DataFrame(info["results"]).T.reset_index().rename(columns={"index": "model"})
res = res[["model", "MAE", "RMSE", "R2", "MAPE_pct", "train_seconds"]].round(3)
best = res.loc[res["MAE"].idxmin(), "model"]
baseline_mae = res.iloc[0]["MAE"]
res["MAE improvement vs baseline"] = (100 * (1 - res["MAE"] / baseline_mae)).round(1).astype(str) + " %"
theme.section_header("SCORECARD", "Test-year metrics per model (best values highlighted)")
st.dataframe(res.style.format(precision=3, na_rep="—").highlight_min(subset=["MAE", "RMSE"], color="rgba(70,167,88,0.32)")
                      .highlight_max(subset=["R2"], color="rgba(70,167,88,0.32)"),
             hide_index=True, width='stretch')
st.success(f"Best model: **{best}** — MAE {res.loc[res['MAE'].idxmin(), 'MAE']:.2f} "
           f"(baseline {baseline_mae:.2f}).")

c1, c2 = st.columns(2)
with c1:
    theme.section_header("MAE BY MODEL", "Lower is better")
    fig = px.bar(res, x="model", y="MAE", text="MAE", color="model",
                 color_discrete_map={mm: (theme.SAFFRON if mm == best else theme.KHAKI) for mm in res["model"]})
    fig.update_traces(texttemplate="%{text:.1f}", textposition="outside", showlegend=False,
                      textfont=dict(family=theme.FONT_MONO, color=theme.TEXT), cliponaxis=False)
    fig.update_layout(height=360, margin=dict(t=24, b=10), xaxis_title="")
    fig.update_xaxes(tickfont=dict(family=theme.FONT_UI, size=13, color=theme.TEXT))
    theme.chart(fig)
with c2:
    theme.section_header("FEATURE IMPORTANCE", "Random Forest feature importance (top 15)")
    imp = pd.Series(info["rf_feature_importance"]).sort_values()
    fig = px.bar(imp, orientation="h", labels={"value": "importance", "index": "feature"})
    fig.update_traces(marker_color=theme.KHAKI)
    fig.update_layout(height=360, margin=dict(t=10, b=10), showlegend=False)
    fig.update_yaxes(tickfont=dict(family=theme.FONT_MONO, size=11, color=theme.TEXT))
    theme.chart(fig)

theme.section_header("PREDICTED VS ACTUAL", "Random Forest, test year (dashed line = perfect prediction)")
pred = load_predictions(task)
y, yhat = ("target", "rf_pred") if task == "demand" else ("actual_hours", "rf_pred")
sample = pred.sample(min(3000, len(pred)), random_state=1)
color = "item_id" if task == "demand" else "transport_mode"
fig = px.scatter(sample, x=y, y=yhat, color=color, opacity=0.5,
                 labels={y: "actual", yhat: "predicted"})
lim = [0, float(max(sample[y].max(), sample[yhat].max()))]
fig.add_shape(type="line", x0=lim[0], y0=lim[0], x1=lim[1], y1=lim[1], line=dict(dash="dash", color=theme.SAND))
fig.update_layout(height=460, margin=dict(t=10, b=10))
theme.chart(fig)

with st.expander("Residual distribution"):
    resid = (pred[y] - pred[yhat])
    fig = px.histogram(resid, nbins=60, labels={"value": "actual − predicted"})
    fig.update_layout(height=300, showlegend=False, margin=dict(t=10, b=10))
    theme.chart(fig)

with st.expander("Why these metrics?"):
    st.markdown("""
- **MAE** — average absolute error in the target's own units; easy to explain to a planner.
- **RMSE** — penalises large misses more; a gap between RMSE and MAE means occasional big errors (e.g. road closures).
- **R²** — share of variance explained; 1.0 is perfect, 0 is no better than predicting the mean.
- **MAPE** — percentage error; unreliable when the actual is near zero, so read it with MAE.
- A **chronological split** is used because a random split would let the model see the future and inflate every score.
""")
footer()
