"""
Diagnostics and evaluation for the appliance energy forecasting project.

Two groups of functions:

1. Stationarity diagnostics
       adf_test, print_adf_result, plot_acf_pacf, plot_differenced_series

2. Forecast evaluation
       mae, rmse, mase, bias, evaluate_forecast, compare_models
       rolling_origin_forecast
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from statsmodels.tsa.stattools import adfuller
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf


# ============================================================
# 1. Stationarity diagnostics
# ============================================================

def adf_test(series, name=""):
    """
    Augmented Dickey-Fuller test for a unit root.

    Null hypothesis: the series has a unit root (non-stationary).
    A p-value below 0.05 means we reject the null and treat the
    series as stationary.
    """
    result = adfuller(series, autolag="AIC")

    return {
        "Series": name,
        "ADF Statistic": result[0],
        "p-value": result[1],
        "Lags Used": result[2],
        "Observations": result[3],
        "Critical Value (1%)": result[4]["1%"],
        "Critical Value (5%)": result[4]["5%"],
        "Critical Value (10%)": result[4]["10%"],
    }


def print_adf_result(output):
    """Print an ADF test result in a readable form."""
    print("ADF Test Results:")
    print("-" * 50)

    for key, value in output.items():
        if isinstance(value, float):
            print(f"{key:30s}: {value:.6f}")
        else:
            print(f"{key:30s}: {value}")

    print("-" * 50)

    if output["p-value"] <= 0.05:
        print("Result: Series is STATIONARY (reject null hypothesis)")
    else:
        print("Result: Series is NON-STATIONARY (fail to reject null hypothesis)")


def plot_acf_pacf(series, lags=40, figsize=(14, 4)):
    """Plot the ACF and PACF side by side."""
    fig, axes = plt.subplots(1, 2, figsize=figsize)

    plot_acf(series, lags=lags, ax=axes[0])
    plot_pacf(series, lags=lags, ax=axes[1])

    axes[0].set_title("ACF")
    axes[1].set_title("PACF")

    fig.tight_layout()
    return fig


def plot_differenced_series(series, max_lags=2, figsize=(14, 5)):
    """Plot the original series alongside its first and second differences."""
    fig, axes = plt.subplots(max_lags + 1, 1, figsize=figsize)

    series.plot(ax=axes[0])
    axes[0].set_title("Original series")

    if max_lags >= 1:
        series.diff().dropna().plot(ax=axes[1])
        axes[1].set_title("First difference")

    if max_lags >= 2:
        series.diff().diff().dropna().plot(ax=axes[2])
        axes[2].set_title("Second difference")

    fig.tight_layout()
    return fig


# ============================================================
# 2. Forecast accuracy metrics
# ============================================================

def mae(y_true, y_pred):
    """Mean absolute error."""
    return np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred)))


def rmse(y_true, y_pred):
    """Root mean squared error."""
    return np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2))


def mase(y_true, y_pred, y_train, seasonality=24):
    """
    Mean absolute scaled error.

    The forecast error is scaled by the average in-sample error of a
    seasonal naive forecast on the training data. This makes the metric
    unit-free and directly interpretable:

        MASE < 1  : better than an in-sample seasonal naive forecast
        MASE = 1  : equal to it
        MASE > 1  : worse than it
    """
    y_train = pd.Series(y_train).astype(float)

    seasonal_errors = np.abs(
        y_train.iloc[seasonality:].values - y_train.iloc[:-seasonality].values
    )

    scale = seasonal_errors.mean()

    if scale == 0:
        return np.nan

    return mae(y_true, y_pred) / scale


def bias(y_true, y_pred):
    """
    Mean forecast error.

    Positive means the model over-forecasts on average,
    negative means it under-forecasts.
    """
    return np.mean(np.asarray(y_pred) - np.asarray(y_true))


def coverage(y_true, lower, upper):
    """
    Empirical coverage of a prediction interval.

    The proportion of observations that fall inside the interval. A
    well-calibrated 80% interval should cover about 80% of observations.
    """
    y_true = np.asarray(y_true)

    return np.mean(
        (y_true >= np.asarray(lower)) & (y_true <= np.asarray(upper))
    )


def evaluate_forecast(name, y_true, y_pred, y_train, seasonality=24):
    """
    Compute all four required metrics for one forecast.

    Returns a dict with the columns required in
    outputs/metrics/model_comparison.csv.
    """
    y_true = pd.Series(y_true).astype(float)
    y_pred = pd.Series(np.asarray(y_pred), index=y_true.index).astype(float)

    return {
        "model": name,
        "MAE": mae(y_true, y_pred),
        "RMSE": rmse(y_true, y_pred),
        "MASE": mase(y_true, y_pred, y_train, seasonality=seasonality),
        "Bias": bias(y_true, y_pred),
    }


def compare_models_dual_mase(forecasts, y_true, y_train,
                             daily_period=24, weekly_period=168,
                             sort_by="MASE_daily"):
    """
    Comparison table reporting MASE against both seasonal periods.

    The daily and weekly seasonal naive forecasts give different scales,
    and a model can look better against one than the other. Reporting
    both avoids a conclusion that depends on an arbitrary choice.
    """
    rows = []

    for name, pred in forecasts.items():
        pred = pd.Series(pred).reindex(y_true.index)
        valid = pred.notna() & y_true.notna()

        yt = y_true.loc[valid]
        yp = pred.loc[valid]

        rows.append({
            "model": name,
            "MAE": mae(yt, yp),
            "RMSE": rmse(yt, yp),
            "MASE_daily": mase(yt, yp, y_train, seasonality=daily_period),
            "MASE_weekly": mase(yt, yp, y_train, seasonality=weekly_period),
            "Bias": bias(yt, yp),
        })

    return (
        pd.DataFrame(rows)
        .sort_values(sort_by)
        .reset_index(drop=True)
    )


def compare_models(forecasts, y_true, y_train, seasonality=24, sort_by="MASE"):
    """
    Evaluate several forecasts and return a sorted comparison table.

    Parameters
    ----------
    forecasts : dict
        Mapping of model name to forecast Series.
    y_true : pd.Series
        Observed values over the evaluation period.
    y_train : pd.Series
        Training data, used for the MASE scale.

    Returns
    -------
    pd.DataFrame with one row per model.
    """
    rows = []

    for name, pred in forecasts.items():
        pred = pd.Series(pred).reindex(y_true.index)

        valid = pred.notna() & y_true.notna()

        rows.append(
            evaluate_forecast(
                name=name,
                y_true=y_true.loc[valid],
                y_pred=pred.loc[valid],
                y_train=y_train,
                seasonality=seasonality,
            )
        )

    return (
        pd.DataFrame(rows)
        .sort_values(sort_by)
        .reset_index(drop=True)
    )


# ============================================================
# 3. Rolling-origin evaluation
# ============================================================

def rolling_origin_forecast(y, forecast_fn, test_steps, horizon):
    """
    Rolling-origin (walk-forward) evaluation.

    The test period is divided into consecutive blocks of length
    `horizon`. For each block the model only sees data up to the start
    of that block, then forecasts `horizon` steps ahead.

    This matches the assignment task of forecasting the next 24 hours,
    while still evaluating over the final 14 days.

    Parameters
    ----------
    y : pd.Series
        The full series.
    forecast_fn : callable
        Function with signature (y_history, horizon, index) -> pd.Series.
    test_steps : int
        Length of the test period, e.g. 14 * 24.
    horizon : int
        Forecast horizon for each origin, e.g. 24.

    Returns
    -------
    pd.Series of forecasts covering the whole test period.
    """
    n_origins = test_steps // horizon
    split = len(y) - test_steps

    pieces = []

    for i in range(n_origins):
        origin = split + i * horizon

        y_history = y.iloc[:origin]
        target_index = y.index[origin: origin + horizon]

        pieces.append(forecast_fn(y_history, horizon, target_index))

    return pd.concat(pieces)


# ============================================================
# 4. Statistical comparison of forecasts
# ============================================================

def diebold_mariano(y_true, pred_a, pred_b, horizon=24, power=1):
    """
    Diebold-Mariano test for equal forecast accuracy.

    Null hypothesis: the two forecasts have equal expected loss.
    A small p-value means the difference in accuracy is unlikely to be
    down to chance on this test period.

    The loss differential of h-step forecasts is autocorrelated up to lag
    h-1, so a HAC (Newey-West) variance estimator is used.

    Parameters
    ----------
    power : int
        1 for absolute error (comparable to MAE and MASE),
        2 for squared error (comparable to RMSE).

    Returns
    -------
    dict with the statistic, p-value, and mean loss differential.
    A negative differential means `pred_a` has the lower loss.
    """
    from scipy import stats

    y_true = np.asarray(y_true, dtype=float)
    e_a = np.abs(y_true - np.asarray(pred_a, dtype=float)) ** power
    e_b = np.abs(y_true - np.asarray(pred_b, dtype=float)) ** power

    d = e_a - e_b
    n = len(d)
    d_mean = d.mean()

    # Newey-West long-run variance with lag truncation at horizon - 1
    max_lag = max(0, horizon - 1)
    gamma0 = np.sum((d - d_mean) ** 2) / n
    var = gamma0

    for lag in range(1, max_lag + 1):
        if lag >= n:
            break
        cov = np.sum((d[lag:] - d_mean) * (d[:-lag] - d_mean)) / n
        weight = 1 - lag / (max_lag + 1)
        var += 2 * weight * cov

    if var <= 0:
        return {
            "statistic": np.nan,
            "p_value": np.nan,
            "mean_loss_differential": d_mean,
        }

    statistic = d_mean / np.sqrt(var / n)
    p_value = 2 * (1 - stats.norm.cdf(abs(statistic)))

    return {
        "statistic": statistic,
        "p_value": p_value,
        "mean_loss_differential": d_mean,
    }


def pairwise_dm_matrix(forecasts, y_true, horizon=24, power=1):
    """
    Run the Diebold-Mariano test for every pair of forecasts.

    Returns
    -------
    pd.DataFrame of p-values. Row model vs column model.
    """
    names = list(forecasts)
    out = pd.DataFrame(index=names, columns=names, dtype=float)

    for a in names:
        for b in names:
            if a == b:
                out.loc[a, b] = np.nan
                continue

            result = diebold_mariano(
                y_true,
                forecasts[a].reindex(y_true.index),
                forecasts[b].reindex(y_true.index),
                horizon=horizon,
                power=power,
            )
            out.loc[a, b] = result["p_value"]

    return out
