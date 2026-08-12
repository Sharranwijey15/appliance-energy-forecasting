"""
Tests for feature engineering.

The most important tests here are the leakage checks: a feature that
depends on the value it is used to predict would inflate accuracy without
the model having learned anything useful.
"""

import numpy as np
import pandas as pd
import pytest

from appliance_energy.features import (
    add_time_features,
    add_lag_features,
    add_rolling_features,
    make_feature_table,
    feature_groups,
    TIME_FEATURE_COLS,
    INDOOR_TEMP_COLS,
    OUTDOOR_WEATHER_COLS,
)


HORIZON = 24


def test_lag_features_do_not_use_future_target_values(counting_frame):
    """
    On a series where value equals position, lag_k at position t must equal
    t - k. A value greater than t would mean the feature had read ahead.
    """
    table = make_feature_table(counting_frame, min_lag=1)

    lag_cols = [c for c in table.columns if c.startswith("lag_")]
    assert lag_cols, "no lag features were created"

    for _, row in table.iloc[::50].iterrows():
        position = row["Appliances"]

        for col in lag_cols:
            lag = int(col.split("_")[1])
            assert row[col] == position - lag, f"{col} is wrong at position {position}"
            assert row[col] < position, f"{col} used a future value"


def test_rolling_features_are_shifted_before_the_window(counting_frame):
    """
    Without a shift, the rolling window would include the target itself.
    With shift=1 and window=3 on the counting series, roll_mean_3 at
    position t must be the mean of t-3, t-2 and t-1.
    """
    table = make_feature_table(counting_frame, min_lag=1)

    row = table.iloc[100]
    position = row["Appliances"]

    expected = np.mean([position - 3, position - 2, position - 1])

    assert np.isclose(row["roll_mean_3"], expected)
    assert row["roll_mean_3"] < position


def test_min_lag_makes_every_feature_available_at_the_origin(counting_frame):
    """
    With min_lag equal to the forecast horizon, forecasting t+1 to t+24
    from origin t must not require any observation after t.
    """
    table = make_feature_table(counting_frame, min_lag=HORIZON)

    lag_cols = [c for c in table.columns if c.startswith("lag_")]

    origin_position = 400

    for step in range(1, HORIZON + 1):
        target_position = origin_position + step
        row = table[table["Appliances"] == float(target_position)]

        if row.empty:
            continue

        row = row.iloc[0]

        for col in lag_cols:
            assert row[col] <= origin_position, (
                f"{col} at step {step} needs observation {row[col]} "
                f"but the origin is {origin_position}"
            )


def test_min_lag_filters_out_short_lags(counting_frame):
    """Lags shorter than min_lag must not appear in the table."""
    table = make_feature_table(counting_frame, min_lag=HORIZON)

    lags = [int(c.split("_")[1]) for c in table.columns if c.startswith("lag_")]

    assert lags, "no lag features survived the filter"
    assert min(lags) >= HORIZON


def test_time_features_are_correct(counting_frame):
    out = add_time_features(counting_frame)

    for col in TIME_FEATURE_COLS:
        assert col in out.columns

    assert (out["hour"] == out.index.hour).all()
    assert (out["dayofweek"] == out.index.dayofweek).all()
    assert (out["is_weekend"] == (out.index.dayofweek >= 5).astype(int)).all()


def test_cyclical_encoding_keeps_hour_23_next_to_hour_0(counting_frame):
    """
    The point of the sine/cosine encoding is that midnight is adjacent to
    23:00, not 23 units away.
    """
    out = add_time_features(counting_frame)

    def point(hour):
        row = out[out["hour"] == hour].iloc[0]
        return np.array([row["hour_sin"], row["hour_cos"]])

    wrap_distance = np.linalg.norm(point(23) - point(0))
    normal_distance = np.linalg.norm(point(12) - point(13))

    assert np.isclose(wrap_distance, normal_distance, atol=1e-6)


def test_sensors_and_weather_can_be_excluded(counting_frame):
    with_all = make_feature_table(counting_frame, min_lag=HORIZON,
                                  include_sensors=True, include_weather=True)
    without = make_feature_table(counting_frame, min_lag=HORIZON,
                                 include_sensors=False, include_weather=False)

    assert all(c in with_all.columns for c in INDOOR_TEMP_COLS)
    assert all(c in with_all.columns for c in OUTDOOR_WEATHER_COLS)

    assert not any(c in without.columns for c in INDOOR_TEMP_COLS)
    assert not any(c in without.columns for c in OUTDOOR_WEATHER_COLS)

    assert without.shape[1] < with_all.shape[1]


def test_feature_table_has_no_missing_values(counting_frame):
    """Rows with incomplete lag or rolling features must be dropped."""
    table = make_feature_table(counting_frame, min_lag=1)

    assert table.isna().sum().sum() == 0


def test_processed_dataset_has_no_missing_target_values(counting_frame):
    table = make_feature_table(counting_frame, min_lag=1)

    assert table["Appliances"].notna().all()
    assert len(table) > 0


def test_feature_groups_covers_every_column(counting_frame):
    """Every feature must fall into exactly one group."""
    table = make_feature_table(counting_frame, min_lag=1)
    cols = [c for c in table.columns if c != "Appliances"]

    groups = feature_groups(cols)

    assigned = [name for members in groups.values() for name in members]

    assert sorted(assigned) == sorted(cols)
    assert len(assigned) == len(set(assigned)), "a feature appeared in two groups"
