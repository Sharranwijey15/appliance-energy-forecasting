"""Tests for the benchmark forecasting models."""

import numpy as np
import pandas as pd
import pytest

from appliance_energy.models.benchmarks import (
    mean_forecast,
    naive_forecast,
    seasonal_naive_forecast,
    drift_forecast,
    repeat_last_window,
    benchmark_forecast,
    all_benchmark_forecasts,
)


HORIZON = 24


@pytest.fixture
def forecast_index(counting_series):
    return pd.date_range(
        counting_series.index[-1] + pd.Timedelta(hours=1),
        periods=HORIZON,
        freq="h",
    )


def test_forecast_lengths_match_the_horizon(counting_series, forecast_index):
    """Every benchmark must return exactly `horizon` values."""
    forecasts = all_benchmark_forecasts(counting_series, HORIZON, forecast_index)

    for name, forecast in forecasts.items():
        assert len(forecast) == HORIZON, f"{name} returned {len(forecast)} values"
        assert forecast.index.equals(forecast_index), f"{name} has the wrong index"


def test_naive_forecast_repeats_the_last_observation(counting_series):
    forecast = naive_forecast(counting_series, HORIZON)

    assert len(forecast) == HORIZON
    assert (forecast == counting_series.iloc[-1]).all()


def test_mean_forecast_equals_the_training_mean(counting_series):
    forecast = mean_forecast(counting_series, HORIZON)

    assert np.allclose(forecast, counting_series.mean())


def test_seasonal_naive_uses_the_value_one_season_earlier(counting_series):
    """With seasonality m, the first forecast equals the value m steps back."""
    for seasonal_period in [24, 168]:
        forecast = seasonal_naive_forecast(counting_series, HORIZON, seasonal_period)

        assert forecast[0] == counting_series.iloc[-seasonal_period]


def test_seasonal_naive_repeats_cyclically_beyond_one_season(counting_series):
    """A horizon longer than the season wraps back to the start of it."""
    forecast = seasonal_naive_forecast(counting_series, 30, seasonal_period=24)

    assert forecast[24] == forecast[0]


def test_repeat_last_window_matches_seasonal_naive(counting_series):
    """The vectorised form must agree with the loop."""
    loop = seasonal_naive_forecast(counting_series, HORIZON, seasonal_period=24)
    tiled = repeat_last_window(counting_series, window=24, horizon=HORIZON)

    assert np.array_equal(loop, tiled)


def test_drift_extrapolates_a_straight_line(counting_series):
    """
    The counting series rises by exactly 1 each step, so the drift slope
    must be 1 and the forecast must continue the sequence.
    """
    forecast = drift_forecast(counting_series, HORIZON)

    last = counting_series.iloc[-1]

    assert np.isclose(forecast[0], last + 1)
    assert np.isclose(forecast[-1], last + HORIZON)


def test_benchmark_forecast_returns_an_indexed_series(counting_series, forecast_index):
    """The wrapper attaches the DatetimeIndex the evaluation code needs."""
    forecast = benchmark_forecast("naive", counting_series, HORIZON, forecast_index)

    assert isinstance(forecast, pd.Series)
    assert forecast.index.equals(forecast_index)


def test_unknown_benchmark_name_raises(counting_series, forecast_index):
    with pytest.raises(KeyError):
        benchmark_forecast("not_a_model", counting_series, HORIZON, forecast_index)


def test_all_benchmarks_returns_the_expected_names(counting_series, forecast_index):
    """The names must match the columns required in all_forecasts.csv."""
    forecasts = all_benchmark_forecasts(counting_series, HORIZON, forecast_index)

    assert set(forecasts) == {
        "mean",
        "naive",
        "seasonal_naive_daily",
        "seasonal_naive_weekly",
        "drift",
    }


def test_benchmarks_produce_no_missing_values(seasonal_series):
    index = pd.date_range("2016-02-12", periods=HORIZON, freq="h")

    forecasts = all_benchmark_forecasts(seasonal_series, HORIZON, index)

    for name, forecast in forecasts.items():
        assert forecast.notna().all(), f"{name} produced missing values"
