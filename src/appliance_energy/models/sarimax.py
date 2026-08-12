"""
SARIMA / SARIMAX modelling.

Follows the Box-Jenkins workflow from lecture 2:

    1. Assess stationarity and choose the differencing order d
    2. Select p and q by searching over candidate orders and comparing AIC
    3. Estimate the parameters
    4. Check the residuals

The grid search functions follow the `optimize_ARIMA` pattern from the
ARMA case study tutorial: build a list of candidate orders with
itertools.product, fit each one, record the AIC, and return a DataFrame
sorted so the best model is at the top.
"""

import time
import warnings

import numpy as np
import pandas as pd

from statsmodels.tsa.statespace.sarimax import SARIMAX

# tqdm gives a progress bar during the grid search, as used in the
# tutorials. It is optional so the code still runs without it.
try:
    from tqdm.auto import tqdm
    TQDM_AVAILABLE = True
except ImportError:
    TQDM_AVAILABLE = False

    def tqdm(iterable, **kwargs):
        return iterable


def fit_sarimax(y_train, order, seasonal_order=(0, 0, 0, 0),
                exog=None, trend=None, maxiter=50, disp=False):
    """
    Fit a single SARIMAX model.

    enforce_stationarity and enforce_invertibility are switched off so the
    optimiser can explore the whole parameter space during a grid search
    without failing on borderline models.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        model = SARIMAX(
            y_train,
            exog=exog,
            order=order,
            seasonal_order=seasonal_order,
            trend=trend,
            enforce_stationarity=False,
            enforce_invertibility=False,
        )

        model_fit = model.fit(disp=disp, maxiter=maxiter)

    return model_fit


def optimize_ARIMA(endog, order_list, seasonal_order=(0, 0, 0, 0),
                   exog=None, maxiter=50, cache_path=None):
    """
    Fit every candidate order and rank the results by AIC.

    AIC = -2 log(L) + 2k, where k is the number of parameters and L the
    maximised likelihood. Lower is better, so the best model appears at
    the top of the returned DataFrame.

    Parameters
    ----------
    endog : pd.Series
        The training series.
    order_list : list of (p, d, q) tuples
        Candidate orders, normally built with itertools.product.
    seasonal_order : tuple
        Held fixed while the non-seasonal orders are searched.
    cache_path : Path or None
        If given, results are written after every fit so an interrupted
        search can still be inspected.

    Returns
    -------
    pd.DataFrame with columns: (p,d,q), p, d, q, AIC, BIC, converged, seconds
    """
    results = []
    started = time.time()

    print(f"Fitting {len(order_list)} models. Fixed seasonal order: {seasonal_order}")

    for order in tqdm(order_list, desc="ARIMA grid search"):
        fit_started = time.time()

        try:
            model_fit = fit_sarimax(
                endog,
                order=order,
                seasonal_order=seasonal_order,
                exog=exog,
                maxiter=maxiter,
            )
            aic, bic, converged = model_fit.aic, model_fit.bic, True

            if not np.isfinite(aic):
                aic, bic, converged = np.inf, np.inf, False

        except Exception:
            # A failed fit is recorded rather than stopping the search
            aic, bic, converged = np.inf, np.inf, False

        results.append({
            "(p,d,q)": str(order),
            "p": order[0],
            "d": order[1],
            "q": order[2],
            "AIC": aic,
            "BIC": bic,
            "converged": converged,
            "seconds": time.time() - fit_started,
        })

        if cache_path is not None:
            pd.DataFrame(results).to_csv(cache_path, index=False)

    result_df = (
        pd.DataFrame(results)
        .sort_values("AIC")
        .reset_index(drop=True)
    )

    elapsed = (time.time() - started) / 60
    print(f"Completed in {elapsed:.1f} minutes. "
          f"{int(result_df['converged'].sum())} of {len(order_list)} converged.")

    return result_df


def optimize_SARIMA(endog, order, seasonal_order_list, exog=None,
                    maxiter=50, cache_path=None):
    """
    Search the seasonal terms (P, D, Q, m) for a fixed (p, d, q).

    Seasonal models are much slower to fit than non-seasonal ones, so this
    search is kept small and run only around the best non-seasonal order
    found by `optimize_ARIMA`.

    Returns
    -------
    pd.DataFrame with columns: (P,D,Q,m), P, D, Q, m, AIC, BIC, converged, seconds
    """
    results = []
    started = time.time()

    print(f"Fitting {len(seasonal_order_list)} seasonal models. "
          f"Fixed non-seasonal order: {order}")

    for seasonal_order in tqdm(seasonal_order_list, desc="SARIMA grid search"):
        fit_started = time.time()

        try:
            model_fit = fit_sarimax(
                endog,
                order=order,
                seasonal_order=seasonal_order,
                exog=exog,
                maxiter=maxiter,
            )
            aic, bic, converged = model_fit.aic, model_fit.bic, True

            if not np.isfinite(aic):
                aic, bic, converged = np.inf, np.inf, False

        except Exception:
            aic, bic, converged = np.inf, np.inf, False

        results.append({
            "(P,D,Q,m)": str(seasonal_order),
            "P": seasonal_order[0],
            "D": seasonal_order[1],
            "Q": seasonal_order[2],
            "m": seasonal_order[3],
            "AIC": aic,
            "BIC": bic,
            "converged": converged,
            "seconds": time.time() - fit_started,
        })

        if cache_path is not None:
            pd.DataFrame(results).to_csv(cache_path, index=False)

    result_df = (
        pd.DataFrame(results)
        .sort_values("AIC")
        .reset_index(drop=True)
    )

    print(f"Completed in {(time.time() - started) / 60:.1f} minutes.")

    return result_df


def forecast_with_intervals(model_fit, steps, index=None, exog=None, alpha=0.05):
    """
    Forecast ahead with confidence intervals, following the tutorial
    pattern: get_forecast, then combine the predicted mean with the
    confidence interval into a single frame.

    Returns
    -------
    conf_df : pd.DataFrame with columns Predictions, Lower CI, Upper CI
    """
    predictions_int = model_fit.get_forecast(steps=steps, exog=exog)

    conf_df = pd.concat(
        [predictions_int.predicted_mean, predictions_int.conf_int(alpha=alpha)],
        axis=1,
    )

    conf_df.columns = ["Predictions", "Lower CI", "Upper CI"]

    if index is not None:
        conf_df.index = index

    return conf_df


def rolling_sarimax_forecast(y, order, seasonal_order, test_steps, horizon,
                             exog=None, refit=False, maxiter=50, alpha=0.05,
                             verbose=True):
    """
    Rolling-origin SARIMAX forecast.

    The model is fitted once on the training data and then extended at
    each origin with the newly observed values using `append`, which is
    much faster than refitting and is standard for walk-forward
    evaluation. No future information is used at any origin.

    Set refit=True to refit from scratch at every origin instead.

    Returns
    -------
    forecast : pd.Series covering the test period
    conf_df : pd.DataFrame with Predictions, Lower CI and Upper CI
    """
    n_origins = test_steps // horizon
    split = len(y) - test_steps

    frames = []

    y_train = y.iloc[:split]
    exog_train = exog.iloc[:split] if exog is not None else None

    model_fit = fit_sarimax(y_train, order, seasonal_order,
                            exog=exog_train, maxiter=maxiter)

    for i in range(n_origins):
        origin = split + i * horizon
        target_index = y.index[origin: origin + horizon]

        exog_future = exog.iloc[origin: origin + horizon] if exog is not None else None

        conf_df = forecast_with_intervals(
            model_fit,
            steps=horizon,
            index=target_index,
            exog=exog_future,
            alpha=alpha,
        )

        frames.append(conf_df)

        if verbose:
            print(f"  origin {i + 1}/{n_origins}: {target_index[0]}")

        if i < n_origins - 1:
            new_y = y.iloc[origin: origin + horizon]
            new_exog = exog.iloc[origin: origin + horizon] if exog is not None else None

            if refit:
                y_hist = y.iloc[: origin + horizon]
                exog_hist = exog.iloc[: origin + horizon] if exog is not None else None
                model_fit = fit_sarimax(y_hist, order, seasonal_order,
                                        exog=exog_hist, maxiter=maxiter)
            else:
                model_fit = model_fit.append(new_y, exog=new_exog, refit=False)

    conf_df = pd.concat(frames)

    forecast = conf_df["Predictions"].rename("sarimax")

    return forecast, conf_df
