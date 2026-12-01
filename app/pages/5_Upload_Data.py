import io

import pandas as pd
import plotly.express as px
import streamlit as st

import theme
from common import footer, setup
from src.preprocess import SCHEMAS, clean_demand, clean_shipments, clean_weather, validate_schema

setup("Data Intake", "upload")
st.markdown("""
Upload your own CSV in the same schema as the sample data to run the validation and cleaning
steps on it. Nothing is saved to disk; this page only reports what the pipeline would do.
""")

theme.section_header("INTAKE", "Choose the table, check the expected columns, upload a CSV")
table = st.selectbox("Which table is this?", list(SCHEMAS))
st.code(", ".join(SCHEMAS[table]), language="text")
up = st.file_uploader("CSV file", type=["csv"])

if up is not None:
    df = pd.read_csv(up)
    st.write(f"Loaded **{len(df):,} rows × {len(df.columns)} columns**")
    problems = validate_schema(df, table)
    if problems:
        for p in problems:
            st.error(p)
        st.stop()
    st.success("Schema OK")

    cleaners = {"demand": clean_demand, "shipments": clean_shipments, "weather": clean_weather}
    if table in cleaners:
        clean, log = cleaners[table](df)
        theme.section_header("CLEANING REPORT")
        st.json(log)
        st.write(f"Rows after cleaning: **{len(clean):,}**")
    else:
        clean = df

    theme.section_header("PREVIEW", "First 50 rows after cleaning")
    st.dataframe(clean.head(50), width='stretch', hide_index=True)

    theme.section_header("SUMMARY STATISTICS")
    st.dataframe(clean.describe(include="all").T, width='stretch')

    num = clean.select_dtypes("number").columns.tolist()
    if num:
        col = st.selectbox("Distribution of", num)
        fig = px.histogram(clean, x=col, nbins=50)
        fig.update_layout(height=300, margin=dict(t=10, b=10))
        theme.chart(fig)

    buf = io.StringIO()
    clean.to_csv(buf, index=False)
    st.download_button("Download cleaned CSV", buf.getvalue().encode(), f"{table}_clean.csv", "text/csv")
else:
    st.info("Tip: the sample files in `data/raw/` can be uploaded here to see the cleaning in action.")
footer()
