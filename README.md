# Indian Army Predictive Logistics and Forward Supply Chain Management System

Minor Project (V Semester) · B.Tech. CSE – Data Science · Oriental Institute of Science & Technology, Bhopal
Krashika Gupta (0105CD241116) · Harsh Kumar Raghuwanshi (0105CD241094) · Guide: Prof. Priyanka Dubey

An academic decision-support prototype that forecasts supply demand, estimates delivery time,
flags inventory risk and scores route disruption for a set of **fictional** forward depots, and
presents everything in a Streamlit dashboard. It uses **synthetic data only** and is not connected
to any operational system.

## Quick start (about 3 minutes)

```bash
# 1. Python 3.10+ recommended. Create and activate a virtual environment (optional but advised)
python -m venv .venv
.venv\Scripts\activate            # Windows
source .venv/bin/activate         # Linux / macOS

# 2. Install dependencies (use requirements-dev.txt to also get Jupyter/Matplotlib for the EDA notebook)
pip install -r requirements.txt

# 3. Generate data, clean it, train and evaluate the models (~40 s)
python run_pipeline.py            # add --quick for a faster, smaller Random Forest

# 4. Launch the dashboard
streamlit run app/Home.py
```

Then open http://localhost:8501. Run `pytest -q` to execute the test suite (7 tests, ~35 s).

**Online demo:** the repository is ready for Streamlit Community Cloud. Push it to GitHub, then on
share.streamlit.io create an app with main file `app/Home.py` and Python 3.12 (Advanced settings).
The processed data and trained models are committed, so the app starts without running the pipeline.

## What it does

| Question a planner asks | Module | Method |
|---|---|---|
| How much of each item will a depot need next week? | `src/models.py` → demand | Naive and 7-day moving-average baselines, Linear Regression, **Random Forest** |
| Will current stock run out before the next delivery? | `src/inventory.py` | Days of cover, reorder point, Red / Amber / Green with configurable thresholds |
| How long will a delivery take on this route today? | `src/models.py` → ETA | Planned-hours and group-mean baselines, Linear Regression, **Random Forest** |
| How risky is the route because of weather or terrain? | `src/risk.py` | Transparent weighted score 0–100 (road closure, snow, rain, visibility, terrain) |

## Results (test year 2025, never seen in training)

Demand forecasting, 7 days ahead (17,184 test rows):

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Naive (yesterday) | 210.2 | 534.5 | 0.950 |
| Moving Average (7d) | 171.6 | 473.9 | 0.961 |
| Linear Regression | 192.0 | 454.6 | 0.964 |
| **Random Forest** | **133.7** | **319.7** | **0.982** |

Delivery-time estimation, hours (1,875 test shipments):

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Planned hours (as given) | 4.50 | 28.17 | 0.596 |
| Mean per depot + mode | 4.54 | 26.16 | 0.651 |
| Linear Regression | 4.27 | 23.41 | 0.721 |
| **Random Forest** | **2.04** | **13.70** | **0.904** |

Random Forest cuts demand MAE by 22 % against the best baseline and delivery-time MAE by 55 %.
Full numbers, feature importances and plots are on the dashboard's **Model Evaluation** page and in
`models/metrics.json`.

## Project structure

```
army-predictive-logistics/
├── app/
│   ├── Home.py                    # overview KPIs
│   ├── common.py                  # shared loaders (cached)
│   └── pages/
│       ├── 1_Demand_Forecast.py   # actual vs forecast, model toggle, 7-day table
│       ├── 2_Inventory_Alerts.py  # colour-coded alert table, threshold sliders
│       ├── 3_Routes_and_ETA.py    # risk map (Folium), ETA calculator
│       ├── 4_Model_Evaluation.py  # metrics, feature importance, pred vs actual
│       └── 5_Upload_Data.py       # validate and clean your own CSV
├── src/
│   ├── config.py                  # paths, depots, items, constants
│   ├── generate_data.py           # synthetic data with documented patterns
│   ├── preprocess.py              # schema validation and cleaning
│   ├── features.py                # lags, rolling stats, calendar, weather joins
│   ├── models.py                  # training, chronological split, metrics, saving
│   ├── inventory.py               # days of cover, reorder point, status
│   └── risk.py                    # route risk score
├── data/
│   ├── raw/                       # generated CSVs (with planted quality issues)
│   ├── processed/                 # cleaned CSVs
│   └── DATA_DICTIONARY.md         # every column and every assumption
├── models/                        # .pkl models, metrics.json, test predictions
├── notebooks/01_EDA.ipynb         # exploratory data analysis
├── tests/test_pipeline.py         # pytest suite
├── run_pipeline.py                # one command rebuilds everything
└── requirements.txt
```

## Pipeline

```
synthetic data  →  validate & clean  →  features  →  models (baselines, LR, RF)  →  alerts & risk  →  dashboard
 generate_data      preprocess          features      models                        inventory, risk     app/
```

- **Chronological split**: train 2023–2024, test 2025. A random split would leak future information.
- **No leakage in lags**: every lag and rolling feature is shifted by one day within its depot-item series.
- **Baselines first**: every ML number is reported next to a simple baseline.
- **Reproducible**: seed 42 everywhere; `python run_pipeline.py` rebuilds identical data and metrics.

## Data

Synthetic, three years daily, 8 fictional depots × 6 supply items, plus weather and 6,000 shipments.
Seasonality (winter fuel and clothing at altitude, summer water in the desert, monsoon effects),
weekly rhythm, weather-driven delays and a few percent of deliberate data-quality problems are built
in and documented in `data/DATA_DICTIONARY.md`.

## Scope and limitations

- Academic prototype for learning and demonstration. Not validated on real data and not for operational use.
- Depot names, coordinates, routes and figures are invented.
- Predictions are only as good as the synthetic patterns; the README figures describe performance on that data.
- Future scope (not implemented): live weather or GIS APIs, uncertainty intervals, role-based access, cloud deployment.

## Troubleshooting

| Symptom | Fix |
|---|---|
| Dashboard says data not found | Run `python run_pipeline.py` from the project root |
| `ModuleNotFoundError: src` | Start Streamlit from the project root: `streamlit run app/Home.py` |
| Map does not show | `pip install folium streamlit-folium`; the page falls back to a plain point map |
| Training is slow | `python run_pipeline.py --quick` |
