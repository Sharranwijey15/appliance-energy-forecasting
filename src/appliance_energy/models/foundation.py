"""
Time-series foundation model forecasting with Chronos.

Chronos (Amazon) is a pretrained transformer that tokenises a numerical
time series and predicts the next values, in the same way a language
model predicts the next token. It is used here **zero-shot**: the weights
are not fine-tuned on the appliance data at all. The model sees only a
window of past target values and returns a predictive distribution over
the next 24 hours.

Chronos-2 expects a long-format DataFrame with an id column, a timestamp
column and a target column, and returns a DataFrame of quantiles.

Because it has no access to covariates, it is a harsher test than the
feature-based model faced, which matters when reading the comparison.
"""

import numpy as np
import pandas as pd

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

try:
    from chronos import Chronos2Pipeline
    CHRONOS_AVAILABLE = True
    CHRONOS_IMPORT_ERROR = None
except ImportError as exc:
    Chronos2Pipeline = None
    CHRONOS_AVAILABLE = False
    CHRONOS_IMPORT_ERROR = str(exc)


DEFAULT_MODEL = "amazon/chronos-2"
QUANTILE_LEVELS = [0.1, 0.5, 0.9]


def load_chronos(model_name=DEFAULT_MODEL, device_map=None):
    """
    Load a pretrained Chronos pipeline.

    The weights are downloaded from Hugging Face the first time this runs
    and cached locally afterwards.

    Parameters
    ----------
    model_name : str
        Hugging Face model id, e.g. 'amazon/chronos-2'.
    device_map : str or None
        'cpu', 'cuda' or 'mps'. Detected automatically if None.
    """
    if not CHRONOS_AVAILABLE:
        raise ImportError(
            "chronos-forecasting is not installed, or the installed version "
            "predates Chronos-2.\n"
            "Install or upgrade with:  pip install -U chronos-forecasting\n"
            f"Original import error: {CHRONOS_IMPORT_ERROR}"
        )

    if device_map is None:
        device_map = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"Loading {model_name} on {device_map} ...")

    pipeline = Chronos2Pipeline.from_pretrained(
        model_name,
        device_map=device_map,
    )

    print("Loaded.")

    return pipeline


def make_context_df(history, series_id="appliances"):
    """
    Convert a history Series into the long-format DataFrame Chronos-2
    expects: one row per observation with an id, a timestamp and a target.
    """
    return pd.DataFrame({
        "id": series_id,
        "timestamp": history.index,
        "target": history.to_numpy(),
    })


def get_quantile_column(frame, q):
    """
    Find the column holding a given quantile.

    Chronos versions differ in whether the quantile column is named with a
    float or a string, so several forms are tried.
    """
    possible = [q, str(q), f"{q:.1f}", f"{q:.2f}"]

    for col in possible:
        if col in frame.columns:
            return col

    raise KeyError(
        f"Could not find a quantile column for {q}. "
        f"Columns available: {list(frame.columns)}"
    )


def chronos_forecast(pipeline, history, horizon, index,
                     quantile_levels=QUANTILE_LEVELS, series_id="appliances"):
    """
    Produce one zero-shot forecast from a history window.

    Returns
    -------
    point : pd.Series
        The median forecast, used as the point forecast.
    quantiles : pd.DataFrame
        One column per requested quantile level, named q0.1, q0.5 and so on.
    """
    context_df = make_context_df(history, series_id=series_id)

    pred_df = pipeline.predict_df(
        context_df,
        prediction_length=horizon,
        quantile_levels=list(quantile_levels),
        id_column="id",
        timestamp_column="timestamp",
        target="target",
    )

    pred_df = pred_df.sort_values("timestamp").tail(horizon)

    quantiles = pd.DataFrame(index=index)

    for level in quantile_levels:
        col = get_quantile_column(pred_df, level)
        quantiles[f"q{level}"] = pred_df[col].to_numpy()

    median_col = f"q{0.5}"

    if median_col in quantiles.columns:
        point = quantiles[median_col].copy()
    elif "predictions" in pred_df.columns:
        point = pd.Series(pred_df["predictions"].to_numpy(), index=index)
    else:
        point = quantiles.iloc[:, 0].copy()

    point.name = "foundation_model"

    return point, quantiles


def rolling_chronos_forecast(pipeline, y, test_steps, horizon,
                             context_length=512,
                             quantile_levels=QUANTILE_LEVELS,
                             series_id="appliances", verbose=True):
    """
    Rolling-origin Chronos forecast, matching the scheme used for every
    other model in this project.

    At each origin the model receives only the observations up to that
    point, truncated to the most recent `context_length` values.

    Returns
    -------
    forecast : pd.Series covering the test period
    quantiles : pd.DataFrame of predictive quantiles
    """
    n_origins = test_steps // horizon
    split = len(y) - test_steps

    points, quantile_frames = [], []

    for i in range(n_origins):
        origin = split + i * horizon
        target_index = y.index[origin: origin + horizon]

        history = y.iloc[:origin].iloc[-context_length:]

        point, quantiles = chronos_forecast(
            pipeline,
            history=history,
            horizon=horizon,
            index=target_index,
            quantile_levels=quantile_levels,
            series_id=series_id,
        )

        points.append(point)
        quantile_frames.append(quantiles)

        if verbose:
            print(f"  origin {i + 1}/{n_origins}: {target_index[0]} "
                  f"(context {len(history)} points)")

    forecast = pd.concat(points)
    forecast.name = "foundation_model"

    return forecast, pd.concat(quantile_frames)
