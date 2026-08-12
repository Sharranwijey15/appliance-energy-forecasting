"""
Central configuration for the appliance energy forecasting project.

All paths, constants, and modelling settings live here so that every
script and notebook uses the same values.
"""

from pathlib import Path

# ------------------------------------------------------------
# Paths
# ------------------------------------------------------------

# config.py lives at src/appliance_energy/config.py,
# so the project root is two levels up from this file's folder.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

OUTPUT_DIR = PROJECT_ROOT / "outputs"
FORECAST_DIR = OUTPUT_DIR / "forecasts"
METRICS_DIR = OUTPUT_DIR / "metrics"
FIGURE_DIR = OUTPUT_DIR / "figures"
MODEL_DIR = OUTPUT_DIR / "model_objects"

# ------------------------------------------------------------
# Data settings
# ------------------------------------------------------------

DATA_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/"
    "00374/energydata_complete.csv"
)

RAW_FILE = RAW_DIR / "energydata_complete.csv"
HOURLY_FILE = PROCESSED_DIR / "appliance_hourly.csv"

TARGET = "Appliances"

# ------------------------------------------------------------
# Forecasting settings (hourly data)
# ------------------------------------------------------------

DAILY_PERIOD = 24        # 24 hourly observations = 1 day
WEEKLY_PERIOD = 168      # 168 hourly observations = 1 week

TEST_STEPS = 14 * 24     # final 14 days used as the test set
HORIZON = 24             # main forecast task: next 24 hours

RANDOM_STATE = 0


def make_output_dirs():
    """Create all output folders if they do not already exist."""
    for path in [
        RAW_DIR,
        PROCESSED_DIR,
        FORECAST_DIR,
        METRICS_DIR,
        FIGURE_DIR,
        MODEL_DIR,
    ]:
        path.mkdir(parents=True, exist_ok=True)
