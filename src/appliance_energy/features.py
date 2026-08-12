"""
Feature engineering for the feature-based machine-learning model.

Three groups of features are built:

1. Time features      - derived from the timestamp (hour, day of week, ...)
2. Lag features       - past values of the target
3. Rolling features   - rolling means and standard deviations of the target

The dataset also supplies indoor sensor and outdoor weather variables,
which are passed through unchanged.

A key argument throughout is `min_lag`. It controls the shortest lag the
feature table is allowed to use, which determines whether the resulting
forecast is a true forecast or a conditional one. See
`make_feature_table` for the explanation.
"""

import numpy as np
import pandas as pd


# Columns supplied by the dataset itself
INDOOR_TEMP_COLS = [f"T{i}" for i in range(1, 10)]
INDOOR_HUMIDITY_COLS = [f"RH_{i}" for i in range(1, 10)]
OUTDOOR_WEATHER_COLS = [
    "T_out",
    "Press_mm_hg",
    "RH_out",
    "Windspeed",
    "Visibility",
    "Tdewpoint",
]

TIME_FEATURE_COLS = [
    "hour",
    "dayofweek",
    "is_weekend",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
]


def add_time_features(df):
    """
    Add calendar features derived from the timestamp.

    Hour and day of week are also encoded as sine and cosine pairs so that
    the model sees them as cyclical: hour 23 and hour 0 are adjacent, not
    23 units apart.

    All of these are known in advance for any future timestamp.
    """
    out = df.copy()

    out["hour"] = out.index.hour
    out["dayofweek"] = out.index.dayofweek
    out["is_weekend"] = (out["dayofweek"] >= 5).astype(int)

    out["hour_sin"] = np.sin(2 * np.pi * out["hour"] / 24)
    out["hour_cos"] = np.cos(2 * np.pi * out["hour"] / 24)

    out["dow_sin"] = np.sin(2 * np.pi * out["dayofweek"] / 7)
    out["dow_cos"] = np.cos(2 * np.pi * out["dayofweek"] / 7)

    return out


def add_lag_features(df, target, lags):
    """
    Add lagged values of the target.

    A lag of k means the value observed k hours before the timestamp being
    predicted. Only past values are used, so no future information enters
    the feature table.
    """
    out = df.copy()

    for lag in lags:
        out[f"lag_{lag}"] = out[target].shift(lag)

    return out


def add_rolling_features(df, target, windows, shift=1):
    """
    Add rolling means and standard deviations of the target.

    The target is shifted before the rolling window is applied, which is
    essential: without the shift, the window would include the value being
    predicted and leak the answer into the features.

    `shift` should be at least as large as the forecast horizon if the
    features must be computable at the forecast origin.
    """
    out = df.copy()

    shifted = out[target].shift(shift)

    for window in windows:
        out[f"roll_mean_{window}"] = shifted.rolling(window).mean()
        out[f"roll_std_{window}"] = shifted.rolling(window).std()

    return out


def make_feature_table(df, target="Appliances", min_lag=1,
                       include_sensors=True, include_weather=True,
                       lags=None, windows=None):
    """
    Build the supervised learning table.

    Parameters
    ----------
    min_lag : int
        The shortest lag allowed. This is the argument that decides whether
        the resulting forecast is a true forecast or a conditional one.

        min_lag = 1
            Uses lag_1, lag_2 and so on. These are only available one step
            ahead. Applying them across a 24 hour horizon means feeding the
            model values it could not have known at the forecast origin, so
            the result is a CONDITIONAL forecast.

        min_lag = 24 (equal to the forecast horizon)
            Every lag is at least 24 hours old. When forecasting hours
            t+1 to t+24 from origin t, the value at t+h-24 is always
            already observed. The result is a TRUE forecast that could be
            produced operationally.

    include_sensors : bool
        Indoor temperature and humidity. These would NOT be known in
        advance in a real forecast, so setting this True makes the result
        conditional regardless of min_lag.

    include_weather : bool
        Outdoor weather. In practice these could come from a weather
        forecast, so using them is more defensible than using indoor
        sensors, but the realised values used here are still future
        information.

    Returns
    -------
    pd.DataFrame with the target and all feature columns, rows containing
    missing values removed.
    """
    if lags is None:
        # Lags at meaningful intervals, filtered by min_lag below
        lags = [1, 2, 3, 6, 12, 24, 25, 26, 48, 168]

    if windows is None:
        windows = [3, 6, 12, 24, 168]

    lags = [lag for lag in lags if lag >= min_lag]

    out = add_time_features(df)
    out = add_lag_features(out, target, lags)
    out = add_rolling_features(out, target, windows, shift=min_lag)

    # Decide which of the supplied measured columns to keep
    drop_cols = []

    if not include_sensors:
        drop_cols += INDOOR_TEMP_COLS + INDOOR_HUMIDITY_COLS
        drop_cols += ["lights"]

    if not include_weather:
        drop_cols += OUTDOOR_WEATHER_COLS

    drop_cols = [c for c in drop_cols if c in out.columns]
    out = out.drop(columns=drop_cols)

    return out.dropna()


def feature_groups(feature_names):
    """
    Group feature names into categories, for reporting importance by group.
    """
    groups = {
        "lag": [],
        "rolling": [],
        "time": [],
        "indoor_temperature": [],
        "indoor_humidity": [],
        "outdoor_weather": [],
        "other": [],
    }

    for name in feature_names:
        if name.startswith("lag_"):
            groups["lag"].append(name)
        elif name.startswith("roll_"):
            groups["rolling"].append(name)
        elif name in TIME_FEATURE_COLS:
            groups["time"].append(name)
        elif name in INDOOR_TEMP_COLS:
            groups["indoor_temperature"].append(name)
        elif name in INDOOR_HUMIDITY_COLS:
            groups["indoor_humidity"].append(name)
        elif name in OUTDOOR_WEATHER_COLS:
            groups["outdoor_weather"].append(name)
        else:
            groups["other"].append(name)

    return {k: v for k, v in groups.items() if v}
