"""Tests for data loading and preparation."""

import numpy as np
import pandas as pd
import pytest

from appliance_energy import config
from appliance_energy.data import resample_to_hourly, set_hourly_frequency


def test_resampling_produces_hourly_data():
    """Six 10-minute observations must collapse to one hourly value."""
    index = pd.date_range("2016-01-01", periods=6 * 24, freq="10min")
    df = pd.DataFrame({"Appliances": np.arange(len(index), dtype=float)}, index=index)

    hourly = resample_to_hourly(df)

    assert len(hourly) == 24
    assert (hourly.index.to_series().diff().dropna() == pd.Timedelta(hours=1)).all()


def test_resampling_takes_the_mean_of_each_hour():
    index = pd.date_range("2016-01-01", periods=6, freq="10min")
    df = pd.DataFrame({"Appliances": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0]}, index=index)

    hourly = resample_to_hourly(df)

    assert np.isclose(hourly["Appliances"].iloc[0], 35.0)


def test_hourly_frequency_is_set():
    """
    statsmodels warns on every fit when the index has no frequency, so the
    loader must set one.
    """
    index = pd.DatetimeIndex(
        pd.date_range("2016-01-01", periods=100, freq="h").values
    )
    df = pd.DataFrame({"Appliances": np.arange(100, dtype=float)}, index=index)

    assert df.index.freq is None

    out = set_hourly_frequency(df)

    assert out.index.freq is not None


def test_processed_data_has_no_missing_target_values():
    index = pd.date_range("2016-01-01", periods=600, freq="10min")
    values = np.arange(len(index), dtype=float)
    values[10:20] = np.nan

    df = pd.DataFrame({"Appliances": values}, index=index)

    hourly = resample_to_hourly(df)

    assert hourly["Appliances"].notna().all()


def test_config_constants_are_consistent():
    """The test period must be a whole number of forecast horizons."""
    assert config.TEST_STEPS % config.HORIZON == 0
    assert config.TEST_STEPS == 14 * 24
    assert config.HORIZON == 24
    assert config.DAILY_PERIOD == 24
    assert config.WEEKLY_PERIOD == 168
