"""
Shared pytest fixtures.

The tests use small synthetic series rather than the real dataset so they
run quickly and do not require a download.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def counting_series():
    """
    A series whose value equals its integer position.

    This makes it possible to check exactly which observations a feature
    depends on: if lag_24 at position t equals t - 24, the lag is correct.
    """
    n = 600
    index = pd.date_range("2016-01-01", periods=n, freq="h")
    return pd.Series(np.arange(n, dtype=float), index=index)


@pytest.fixture
def counting_frame(counting_series):
    """A DataFrame version with the extra columns the feature builder expects."""
    df = pd.DataFrame({"Appliances": counting_series})
    df["lights"] = 0.0
    for i in range(1, 10):
        df[f"T{i}"] = 20.0
        df[f"RH_{i}"] = 40.0
    for col in ["T_out", "Press_mm_hg", "RH_out",
                "Windspeed", "Visibility", "Tdewpoint"]:
        df[col] = 1.0
    return df


@pytest.fixture
def seasonal_series():
    """A realistic hourly series with a daily cycle and random noise."""
    rng = np.random.default_rng(0)
    n = 1000
    index = pd.date_range("2016-01-01", periods=n, freq="h")
    hours = index.hour.values
    values = 90 + 40 * np.sin(2 * np.pi * hours / 24) + rng.normal(0, 15, n)
    return pd.Series(values, index=index)
