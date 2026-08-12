"""
End-to-end forecasting pipeline.

Runs the whole analysis in one pass:

     1. Load or download the dataset
     2. Clean and resample to hourly
     3. Build features
     4. Split into training and test sets
     5. Fit the benchmark models
     6. Fit the SARIMAX model
     7. Fit the feature-based model
     8. Call the foundation model
     9. Evaluate every forecast
    10. Save forecasts, metrics and figures

The SARIMAX grid search and the foundation model are both slow, so each
can be skipped. By default the pipeline reuses the specification selected
in Notebook 04 if it has been saved, and falls back to a default order
otherwise.
"""

import time
from itertools import product

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from appliance_energy import config
from appliance_energy.data import prepare_data, load_hourly_data
from appliance_energy.features import make_feature_table
from appliance_energy.evaluation import compare_models, rolling_origin_forecast
from appliance_energy.plotting import plot_forecasts, plot_metric_bars
from appliance_energy.models.benchmarks import all_benchmark_forecasts
from appliance_energy.models.sarimax import (
    optimize_ARIMA,
    optimize_SARIMA,
    rolling_sarimax_forecast,
)
from appliance_energy.models.feature_models import (
    fit_feature_model,
    forecast_feature_model,
)

# Used when no grid search result has been saved
DEFAULT_ORDER = (6, 1, 6)
DEFAULT_SEASONAL_ORDER = (0, 1, 1, 24)

BENCHMARK_NAMES = [
    "mean",
    "naive",
    "seasonal_naive_daily",
    "seasonal_naive_weekly",
    "drift",
]


def step(number, title):
    """Print a numbered pipeline step header."""
    print()
    print("=" * 62)
    print(f"STEP {number}: {title}")
    print("=" * 62)


def load_data(force_download=False):
    """Steps 1 and 2: load or download the data and resample to hourly."""
    step(1, "Load and prepare data")

    if force_download or not config.HOURLY_FILE.exists():
        hourly = prepare_data(force_download=force_download)
    else:
        hourly = load_hourly_data()
        print(f"Loaded cached hourly data from {config.HOURLY_FILE}")

    print(f"Shape: {hourly.shape}")
    print(f"Period: {hourly.index.min()} to {hourly.index.max()}")

    return hourly


def split_data(hourly):
    """Step 4: hold out the final 14 days as the test period."""
    step(4, "Split into training and test sets")

    y = hourly[config.TARGET]

    train = y.iloc[:-config.TEST_STEPS]
    test = y.iloc[-config.TEST_STEPS:]

    print(f"Train: {len(train)} observations, {train.index.min()} to {train.index.max()}")
    print(f"Test:  {len(test)} observations, {test.index.min()} to {test.index.max()}")
    print(f"Horizon: {config.HORIZON} hours")
    print(f"Rolling origins: {config.TEST_STEPS // config.HORIZON}")

    return y, train, test


def run_benchmarks(y):
    """Step 5: the five benchmark forecasts, evaluated rolling-origin."""
    step(5, "Benchmark models")

    forecasts = {}

    for name in BENCHMARK_NAMES:
        def one_model(history, horizon, index, model=name):
            return all_benchmark_forecasts(
                history, horizon, index,
                daily_period=config.DAILY_PERIOD,
                weekly_period=config.WEEKLY_PERIOD,
            )[model]

        forecasts[name] = rolling_origin_forecast(
            y=y,
            forecast_fn=one_model,
            test_steps=config.TEST_STEPS,
            horizon=config.HORIZON,
        )

        print(f"  {name:24s} done")

    return forecasts


def select_sarimax_order(train, run_grid_search=False):
    """
    Choose the SARIMAX specification.

    With run_grid_search=True this performs the full search the assignment
    requires: p in [0,6], d in [0,2], q in [0,6], followed by a seasonal
    search over P, D, Q in {0,1}. Otherwise it reuses the saved selection
    from Notebook 04, or the default order.
    """
    saved = config.METRICS_DIR / "sarimax_selected_model.csv"

    if run_grid_search:
        print("Running the full AIC grid search. This takes several minutes.")

        order_list = list(product(range(0, 7), range(0, 3), range(0, 7)))

        result_df = optimize_ARIMA(
            endog=train,
            order_list=order_list,
            seasonal_order=(0, 0, 0, 0),
            cache_path=config.METRICS_DIR / "sarimax_grid_search.csv",
        )

        best = result_df.iloc[0]
        order = (int(best["p"]), int(best["d"]), int(best["q"]))

        seasonal_order_list = [
            (P, D, Q, config.DAILY_PERIOD)
            for P, D, Q in product([0, 1], [0, 1], [0, 1])
        ]

        seasonal_df = optimize_SARIMA(
            endog=train,
            order=order,
            seasonal_order_list=seasonal_order_list,
            cache_path=config.METRICS_DIR / "sarimax_seasonal_grid.csv",
        )

        best_s = seasonal_df.iloc[0]
        seasonal_order = (
            int(best_s["P"]), int(best_s["D"]),
            int(best_s["Q"]), int(best_s["m"]),
        )

        return order, seasonal_order

    if saved.exists():
        row = pd.read_csv(saved).iloc[0]
        print(f"Reusing the specification selected in Notebook 04: {saved.name}")
        return eval(row["order"]), eval(row["seasonal_order"])

    print("No saved grid search result found; using the default specification.")
    print("Run with --grid-search to perform the full AIC search.")

    return DEFAULT_ORDER, DEFAULT_SEASONAL_ORDER


def run_sarimax(y, train, run_grid_search=False, maxiter=100):
    """Step 6: fit and forecast with SARIMAX."""
    step(6, "SARIMAX model")

    order, seasonal_order = select_sarimax_order(train, run_grid_search)

    print(f"Specification: SARIMA{order}{seasonal_order}")
    print("Fitting. A high-order seasonal model can take several minutes.")

    forecast, conf_df = rolling_sarimax_forecast(
        y=y,
        order=order,
        seasonal_order=seasonal_order,
        test_steps=config.TEST_STEPS,
        horizon=config.HORIZON,
        refit=False,
        maxiter=maxiter,
        verbose=True,
    )

    conf_df.to_csv(config.FORECAST_DIR / "sarimax_confidence_intervals.csv")
    print("Done. Confidence intervals saved.")

    return forecast


def run_feature_model(hourly, train):
    """
    Steps 3 and 7: build the features and fit the feature-based model.

    Only origin-safe features are used: lags of at least HORIZON hours,
    rolling windows shifted by the same amount, and calendar features.
    Indoor sensors are excluded because they would not be known for future
    timestamps.
    """
    step(3, "Build features")

    table = make_feature_table(
        hourly,
        target=config.TARGET,
        min_lag=config.HORIZON,
        include_sensors=False,
        include_weather=True,
    )

    cols = [c for c in table.columns if c != config.TARGET]

    print(f"Feature table: {table.shape[0]} rows, {len(cols)} features")
    print(f"Shortest lag: {config.HORIZON} hours, so every feature is")
    print("available at the forecast origin.")

    step(7, "Feature-based model")

    split_time = train.index[-1]

    tr = table.loc[table.index <= split_time]
    te = table.loc[table.index > split_time]

    model, impl = fit_feature_model(
        X_train=tr[cols],
        y_train=tr[config.TARGET],
        random_state=config.RANDOM_STATE,
    )

    print(f"Implementation: {impl}")
    print(f"Trained on {len(tr)} rows")

    return forecast_feature_model(model, te[cols], te.index)


def run_foundation_model(y, model_name=None, context_length=512):
    """
    Step 8: the foundation model.

    Returns None if chronos-forecasting is unavailable, so the rest of the
    pipeline still completes.
    """
    step(8, "Foundation model")

    try:
        from appliance_energy.models.foundation import (
            load_chronos,
            rolling_chronos_forecast,
            DEFAULT_MODEL,
        )
    except ImportError as exc:
        print("Could not import the foundation model module:")
        print(f"  {exc}")
        print("Skipping. Install with: pip install -U chronos-forecasting")
        return None

    try:
        pipeline = load_chronos(model_name=model_name or DEFAULT_MODEL)
    except Exception as exc:
        print(f"Could not load the model: {type(exc).__name__}: {exc}")
        print("Skipping the foundation model.")
        return None

    forecast, quantiles = rolling_chronos_forecast(
        pipeline=pipeline,
        y=y,
        test_steps=config.TEST_STEPS,
        horizon=config.HORIZON,
        context_length=context_length,
        verbose=True,
    )

    quantiles.to_csv(config.FORECAST_DIR / "foundation_intervals.csv")
    print("Done. Prediction intervals saved.")

    return forecast


def evaluate_all(forecasts, train, test):
    """Step 9: score every forecast on the same test period."""
    step(9, "Evaluation")

    results = compare_models(
        forecasts=forecasts,
        y_true=test,
        y_train=train,
        seasonality=config.DAILY_PERIOD,
        sort_by="MASE",
    )

    print(results.round(3).to_string(index=False))

    return results


def save_outputs(forecasts, results, train, test):
    """Step 10: write the forecasts, metrics and figures to outputs/."""
    step(10, "Save outputs")

    forecast_df = pd.DataFrame({"actual": test})

    # Column order as specified in the Readme
    readme_order = BENCHMARK_NAMES + ["sarimax", "feature_model", "foundation_model"]

    for name in readme_order:
        if name in forecasts:
            forecast_df[name] = forecasts[name].reindex(test.index)

    for name in forecasts:
        if name not in forecast_df.columns:
            forecast_df[name] = forecasts[name].reindex(test.index)

    forecast_path = config.FORECAST_DIR / "all_forecasts.csv"
    metrics_path = config.METRICS_DIR / "model_comparison.csv"

    forecast_df.to_csv(forecast_path)
    results.to_csv(metrics_path, index=False)

    fig = plot_forecasts(
        train=train,
        test=test,
        forecasts=forecasts,
        context=72,
        title="Model forecasts over the test period",
    )
    fig.savefig(config.FIGURE_DIR / "forecast_comparison.png", dpi=150)
    plt.close(fig)

    fig = plot_metric_bars(results, metric="MASE")
    fig.savefig(config.FIGURE_DIR / "model_comparison_mase.png", dpi=150)
    plt.close(fig)

    print("Saved:")
    print(f"  {forecast_path}")
    print(f"  {metrics_path}")
    print(f"  {config.FIGURE_DIR / 'forecast_comparison.png'}")
    print(f"  {config.FIGURE_DIR / 'model_comparison_mase.png'}")

    return forecast_df


def run_pipeline(force_download=False, run_grid_search=False,
                 skip_foundation=False, foundation_model=None,
                 sarimax_maxiter=100):
    """
    Run the complete pipeline.

    Parameters
    ----------
    force_download : bool
        Re-download the raw data even if it is already cached.
    run_grid_search : bool
        Run the full SARIMAX AIC grid search rather than reusing a saved
        or default specification.
    skip_foundation : bool
        Skip the foundation model, which needs chronos-forecasting and
        downloads pretrained weights on first use.
    sarimax_maxiter : int
        Optimiser iterations for the SARIMAX fit. Lower is faster but may
        not fully converge on high-order models.
    """
    started = time.time()

    np.random.seed(config.RANDOM_STATE)
    config.make_output_dirs()

    print("APPLIANCE ENERGY FORECASTING PIPELINE")
    print(f"Target: {config.TARGET}")
    print(f"Horizon: {config.HORIZON} hours")
    print(f"Test period: final {config.TEST_STEPS // 24} days")

    hourly = load_data(force_download=force_download)
    y, train, test = split_data(hourly)

    forecasts = {}
    forecasts.update(run_benchmarks(y))

    forecasts["sarimax"] = run_sarimax(
        y, train,
        run_grid_search=run_grid_search,
        maxiter=sarimax_maxiter,
    )

    forecasts["feature_model"] = run_feature_model(hourly, train)

    if skip_foundation:
        print()
        print("Foundation model skipped (--skip-foundation).")
    else:
        foundation = run_foundation_model(y, model_name=foundation_model)
        if foundation is not None:
            forecasts["foundation_model"] = foundation

    results = evaluate_all(forecasts, train, test)
    forecast_df = save_outputs(forecasts, results, train, test)

    elapsed = (time.time() - started) / 60

    print()
    print("=" * 62)
    print(f"PIPELINE COMPLETE in {elapsed:.1f} minutes")
    print("=" * 62)
    print()
    print(f"Best model: {results.iloc[0]['model']} (MASE {results.iloc[0]['MASE']:.3f})")

    return results, forecast_df
