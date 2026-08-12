"""
Evaluate saved forecasts and print the comparison table.

Reads outputs/forecasts/all_forecasts.csv, so the pipeline must have been
run first.

Usage:
    python scripts/evaluate_models.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from appliance_energy import config
from appliance_energy.data import load_hourly_data
from appliance_energy.evaluation import compare_models, pairwise_dm_matrix


def main():
    forecast_path = config.FORECAST_DIR / "all_forecasts.csv"

    if not forecast_path.exists():
        print(f"No forecasts found at {forecast_path}")
        print("Run the pipeline first:  python scripts/run_pipeline.py")
        return

    all_fc = pd.read_csv(forecast_path, index_col=0, parse_dates=True)

    hourly = load_hourly_data()
    y = hourly[config.TARGET]

    train = y.iloc[:-config.TEST_STEPS]
    test = y.iloc[-config.TEST_STEPS:]

    forecasts = {c: all_fc[c] for c in all_fc.columns if c != "actual"}

    results = compare_models(
        forecasts=forecasts,
        y_true=test,
        y_train=train,
        seasonality=config.DAILY_PERIOD,
        sort_by="MASE",
    )

    print("MODEL COMPARISON")
    print(results.round(3).to_string(index=False))
    print()

    print("DIEBOLD-MARIANO p-VALUES")
    print("Null hypothesis: the two forecasts have equal accuracy")
    dm = pairwise_dm_matrix(forecasts, test, horizon=config.HORIZON)
    order = list(results["model"])
    print(dm.loc[order, order].round(4).to_string())

    results.to_csv(config.METRICS_DIR / "model_comparison.csv", index=False)
    dm.to_csv(config.METRICS_DIR / "diebold_mariano_pvalues.csv")

    print()
    print("Saved to", config.METRICS_DIR)


if __name__ == "__main__":
    main()
