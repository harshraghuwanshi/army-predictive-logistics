"""Central paths and constants shared by the pipeline and the dashboard."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"

START_DATE = "2023-01-01"
END_DATE = "2025-12-31"
TEST_START = "2025-01-01"      # chronological split: train 2023-2024, test 2025
RANDOM_SEED = 42
FORECAST_HORIZON_DAYS = 7

# Fictional depots. Coordinates are invented points inside India and do not
# correspond to any real military installation.
DEPOTS = [
    # id, name, terrain, altitude_m, lat, lon, lead_time_days, hub
    ("D01", "Depot Alpha (High Altitude)", "mountain", 4200, 34.90, 77.20, 7, "Hub North"),
    ("D02", "Depot Bravo (Mountain Pass)", "mountain", 3600, 32.80, 78.10, 6, "Hub North"),
    ("D03", "Depot Charlie (Hill Station)", "hilly", 1900, 31.10, 77.60, 4, "Hub North"),
    ("D04", "Depot Delta (Hill Forest)", "hilly", 1200, 27.30, 94.10, 5, "Hub East"),
    ("D05", "Depot Echo (Desert West)", "desert", 250, 26.90, 70.90, 3, "Hub West"),
    ("D06", "Depot Foxtrot (Desert Border)", "desert", 180, 25.60, 71.50, 4, "Hub West"),
    ("D07", "Depot Golf (Northern Plains)", "plain", 230, 30.70, 74.90, 2, "Hub North"),
    ("D08", "Depot Hotel (Eastern Plains)", "plain", 90, 26.10, 91.60, 3, "Hub East"),
]

ITEMS = [
    # id, name, unit, base daily demand, safety_stock_days
    ("I01", "Rations", "packs", 420, 10),
    ("I02", "Fuel", "litres", 1800, 7),
    ("I03", "Medical Supplies", "kits", 35, 14),
    ("I04", "Winter Clothing", "sets", 25, 20),
    ("I05", "Vehicle Spares", "units", 18, 15),
    ("I06", "Drinking Water", "litres", 5200, 5),
]

TRANSPORT_MODES = ["truck", "air", "mule"]
TERRAINS = ["plain", "hilly", "mountain", "desert"]
