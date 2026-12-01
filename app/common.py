"""Shared loaders and helpers for all dashboard pages."""
import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import MODELS_DIR, PROCESSED_DIR  # noqa: E402
from src.features import load_processed  # noqa: E402

import theme  # noqa: E402  (presentation layer: CSS, HTML helpers, Plotly template)

# Same keys and meaning as before; hues retuned for the dark "Tactical Command Centre" theme.
STATUS_COLORS = {"Red": "#E5484D", "Amber": "#F5A524", "Green": "#46A758"}
RISK_COLORS = {"High": "#E5484D", "Medium": "#F5A524", "Low": "#46A758"}
DISCLAIMER = ("Academic prototype on synthetic data. Depots, coordinates and figures are "
              "fictional; not connected to any operational system.")


def setup(title: str, page: str = "home", header: bool = True):
    """Page config + theme for every page: CSS, top bar, sidebar badge/nav, page header.

    `page` is a key from theme.PAGES (home, demand, inventory, routes, models, upload).
    """
    st.set_page_config(page_title=f"{title} · Forward Supply Command",
                       page_icon=":material/local_shipping:", layout="wide",
                       initial_sidebar_state="expanded")
    theme.inject_css(page)
    theme.sidebar_nav(page)
    theme.ops_topbar(page)
    if header:
        theme.page_header(page, title)


def data_ready() -> bool:
    return (PROCESSED_DIR / "demand.csv").exists() and (MODELS_DIR / "metrics.json").exists()


def require_data():
    if not data_ready():
        st.error("Processed data or trained models not found. Run `python run_pipeline.py` "
                 "from the project folder first.")
        st.stop()


@st.cache_data(show_spinner="Loading data…")
def load_data() -> dict:
    return load_processed(PROCESSED_DIR)


@st.cache_data
def load_metrics() -> dict:
    return json.loads((MODELS_DIR / "metrics.json").read_text())


@st.cache_data
def load_predictions(task: str) -> pd.DataFrame:
    df = pd.read_csv(MODELS_DIR / f"{task}_test_predictions.csv")
    for c in ("date", "target_date"):
        if c in df.columns:
            df[c] = pd.to_datetime(df[c])
    return df


def depot_label_map(depots: pd.DataFrame) -> dict:
    return dict(zip(depots["depot_id"], depots["name"]))


def item_label_map(items: pd.DataFrame) -> dict:
    return dict(zip(items["item_id"], items["name"]))


def footer():
    theme.render(theme.footer_html(DISCLAIMER))
