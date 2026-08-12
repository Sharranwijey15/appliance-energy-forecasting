"""Tests for the evaluation metrics and the rolling-origin scheme."""

import numpy as np
import pandas as pd
import pytest

from appliance_energy.evaluation import (
    mae,
    rmse,
    mase,
    bias,
    evaluate_forecast,
    compare_models,
    rolling_origin_forecast,
    diebold_mariano,
)
from appliance_energy.models.benchmarks import benchmark_forecast


def test_mase_is_zero_for_a_perfect_forecast(seasonal_series):
    """A forecast equal to the truth must score zero on every error metric."""
    train = seasonal_series.iloc[:-24]
    truth = seasonal_series.iloc[-24:]

    assert mae(truth, truth) == 0.0
    assert rmse(truth, truth) == 0.0
    assert bias(truth, truth) == 0.0
    assert mase(truth, truth, train, seasonality=24) == 0.0


def test_mase_equals_one_when_error_matches_the_seasonal_naive_scale():
    """
    MASE is scaled by the in-sample seasonal naive error. If the forecast
    error equals that scale exactly, MASE must be 1.
    """
    train = pd.Series([0.0, 10.0] * 50)      # lag-1 seasonal error is 10 every step
    truth = pd.Series([100.0, 100.0, 100.0])
    forecast = truth + 10

    assert np.isclose(mase(truth, forecast, train, seasonality=1), 1.0)


def test_mase_returns_nan_when_the_scale_is_zero():
    """A constant training series gives a zero scale, which must not divide."""
    train = pd.Series([5.0] * 100)
    truth = pd.Series([1.0, 2.0])
    forecast = pd.Series([1.5, 2.5])

    assert np.isnan(mase(truth, forecast, train, seasonality=24))


def test_bias_sign_and_magnitude():
    """Positive bias means over-forecasting."""
    truth = pd.Series([10.0, 20.0, 30.0])

    assert np.isclose(bias(truth, truth + 5), 5.0)
    assert np.isclose(bias(truth, truth - 3), -3.0)


def test_rmse_penalises_large_errors_more_than_mae():
    truth = pd.Series([0.0] * 10)

    spread = pd.Series([1.0] * 10)                       # ten errors of 1
    concentrated = pd.Series([10.0] + [0.0] * 9)         # one error of 10

    assert np.isclose(mae(truth, spread), mae(truth, concentrated))
    assert rmse(truth, concentrated) > rmse(truth, spread)


def test_evaluate_forecast_returns_the_required_columns(seasonal_series):
    """The keys must match the columns required in model_comparison.csv."""
    train = seasonal_series.iloc[:-24]
    truth = seasonal_series.iloc[-24:]

    row = evaluate_forecast("test", truth, truth * 1.1, train)

    assert set(row) == {"model", "MAE", "RMSE", "MASE", "Bias"}


def test_compare_models_sorts_by_the_chosen_metric(seasonal_series):
    train = seasonal_series.iloc[:-24]
    truth = seasonal_series.iloc[-24:]

    forecasts = {
        "good": truth + 1,
        "bad": truth + 50,
    }

    results = compare_models(forecasts, truth, train, sort_by="MASE")

    assert results.iloc[0]["model"] == "good"
    assert results["MASE"].is_monotonic_increasing


def test_rolling_origin_forecast_covers_the_test_period(counting_series):
    """The forecast must have one value per test point, on the right index."""
    test_steps, horizon = 96, 24

    def naive(history, horizon, index):
        return benchmark_forecast("naive", history, horizon, index)

    forecast = rolling_origin_forecast(
        counting_series, naive, test_steps, horizon,
    )

    assert len(forecast) == test_steps
    assert forecast.index.equals(counting_series.index[-test_steps:])


def test_rolling_origin_does_not_use_future_data(counting_series):
    """
    On the counting series, a naive forecast at each origin must equal the
    position of the last observation before that origin. If any origin saw
    future data, this would not hold.
    """
    test_steps, horizon = 96, 24
    split = len(counting_series) - test_steps

    def naive(history, horizon, index):
        return benchmark_forecast("naive", history, horizon, index)

    forecast = rolling_origin_forecast(
        counting_series, naive, test_steps, horizon,
    )

    for block in range(test_steps // horizon):
        origin_value = counting_series.iloc[split + block * horizon - 1]
        block_values = forecast.iloc[block * horizon: (block + 1) * horizon]

        assert (block_values == origin_value).all()


def test_diebold_mariano_detects_a_clear_difference(seasonal_series):
    rng = np.random.default_rng(0)
    truth = seasonal_series.iloc[-336:]

    good = truth + rng.normal(0, 5, len(truth))
    bad = truth + rng.normal(0, 50, len(truth))

    result = diebold_mariano(truth, good, bad, horizon=24)

    assert result["p_value"] < 0.05
    assert result["mean_loss_differential"] < 0     # `good` has the lower loss


def test_diebold_mariano_is_symmetric(seasonal_series):
    rng = np.random.default_rng(1)
    truth = seasonal_series.iloc[-336:]

    a = truth + rng.normal(0, 10, len(truth))
    b = truth + rng.normal(0, 30, len(truth))

    forward = diebold_mariano(truth, a, b, horizon=24)
    backward = diebold_mariano(truth, b, a, horizon=24)

    assert np.isclose(forward["p_value"], backward["p_value"])
    assert np.isclose(forward["statistic"], -backward["statistic"])
