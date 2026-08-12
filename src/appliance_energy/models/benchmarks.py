"""
Benchmark forecasting models.

These follow the definitions from lecture 1 of the time series content:

    Mean forecast            y_hat(t+h) = mean(y_1 ... y_t)
    Naive forecast           y_hat(t+h) = y_t
    Seasonal naive forecast  y_hat(t+h) = y(t+h-m)
    Drift forecast           y_hat(t+h) = y_t + h * (y_t - y_1) / (t - 1)

The core functions take a history Series and a horizon and return a plain
numpy array, matching the tutorial code. `all_benchmark_forecasts` is a
thin wrapper that attaches a DatetimeIndex so the results can be aligned
with the test period.

Every advanced model in this project is compared against these.
"""

import numpy as np
import pandas as pd


# ------------------------------------------------------------
# Core benchmark functions
# ------------------------------------------------------------

def mean_forecast(history, horizon):
    """
    Mean forecast.

    Every future value is the average of all past observations.
    """
    return np.repeat(history.mean(), horizon)


def naive_forecast(history, horizon):
    """
    Naive forecast.

    Every future value is the most recent observation. This is the
    optimal forecast for a random walk.
    """
    return np.repeat(history.iloc[-1], horizon)


def seasonal_naive_forecast(history, horizon, seasonal_period):
    """
    Seasonal naive forecast.

    Each future value is the observation from one full season earlier.

    For hourly data:
        seasonal_period = 24  -> same hour yesterday
        seasonal_period = 168 -> same hour last week

    If the horizon exceeds one season, the last season repeats cyclically.
    """
    values = []

    for step in range(1, horizon + 1):
        seasonal_index = -seasonal_period + ((step - 1) % seasonal_period)
        values.append(history.iloc[seasonal_index])

    return np.array(values)


def drift_forecast(history, horizon):
    """
    Drift forecast.

    Extrapolates the straight line drawn through the first and last
    observations of the history.
    """
    slope = (history.iloc[-1] - history.iloc[0]) / (len(history) - 1)
    steps = np.arange(1, horizon + 1)

    return history.iloc[-1] + steps * slope


def repeat_last_window(history, window, horizon):
    """
    Repeat the final `window` observations to cover the horizon.

    A vectorised equivalent of the seasonal naive forecast, useful when
    the horizon is much longer than the season.
    """
    values = history.iloc[-window:].to_numpy()
    repeated = np.tile(values, int(np.ceil(horizon / window)))

    return repeated[:horizon]


# ------------------------------------------------------------
# Wrappers for evaluation
# ------------------------------------------------------------

def benchmark_methods(daily_period=24, weekly_period=168):
    """
    Build the dictionary of benchmark methods.

    Each entry maps a model name to a function of (history, horizon), so
    the whole set can be applied in a loop. The names match the columns
    required in outputs/forecasts/all_forecasts.csv.
    """
    return {
        "mean":
            lambda history, horizon: mean_forecast(history, horizon),
        "naive":
            lambda history, horizon: naive_forecast(history, horizon),
        "seasonal_naive_daily":
            lambda history, horizon: seasonal_naive_forecast(
                history, horizon, daily_period),
        "seasonal_naive_weekly":
            lambda history, horizon: seasonal_naive_forecast(
                history, horizon, weekly_period),
        "drift":
            lambda history, horizon: drift_forecast(history, horizon),
    }


def benchmark_forecast(name, history, horizon, index,
                       daily_period=24, weekly_period=168):
    """
    Run one named benchmark and return it as an indexed Series.

    The core functions return plain arrays; the evaluation code needs a
    DatetimeIndex to align forecasts with the observed test values.
    """
    methods = benchmark_methods(daily_period, weekly_period)

    if name not in methods:
        raise KeyError(f"Unknown benchmark '{name}'. Options: {list(methods)}")

    return pd.Series(methods[name](history, horizon), index=index, name=name)


def all_benchmark_forecasts(history, horizon, index,
                            daily_period=24, weekly_period=168):
    """
    Run every benchmark at once.

    Returns
    -------
    dict mapping model name to an indexed forecast Series.
    """
    methods = benchmark_methods(daily_period, weekly_period)

    return {
        name: pd.Series(method(history, horizon), index=index, name=name)
        for name, method in methods.items()
    }
