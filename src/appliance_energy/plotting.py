"""
Plotting helpers for forecast visualisation.
"""

import matplotlib.pyplot as plt


def plot_forecasts(train, test, forecasts, context=72, title=None, figsize=(14, 5)):
    """
    Plot the observed test period against one or more forecasts.

    Parameters
    ----------
    train : pd.Series
        Training data. Only the final `context` points are shown.
    test : pd.Series
        Observed values over the test period.
    forecasts : dict
        Mapping of model name to forecast Series.
    context : int
        Number of training points to show before the test period.
    """
    fig, ax = plt.subplots(figsize=figsize)

    if context > 0:
        train.tail(context).plot(ax=ax, label="Training data", color="grey")

    test.plot(ax=ax, label="Actual", color="black", linewidth=2)

    for name, pred in forecasts.items():
        pred.plot(ax=ax, label=name, alpha=0.8)

    ax.set_title(title or "Forecast comparison")
    ax.set_xlabel("Date")
    ax.set_ylabel("Appliance energy use (Wh)")
    ax.legend(loc="upper left", fontsize=8)

    fig.tight_layout()
    return fig


def plot_metric_bars(results_df, metric="MASE", figsize=(8, 4)):
    """Bar chart of one metric across models."""
    fig, ax = plt.subplots(figsize=figsize)

    data = results_df.set_index("model")[metric].sort_values()
    data.plot(kind="barh", ax=ax)

    ax.set_title(f"{metric} by model (lower is better)")
    ax.set_xlabel(metric)
    ax.set_ylabel("")

    fig.tight_layout()
    return fig


def plot_residuals(y_true, y_pred, name="", figsize=(14, 4)):
    """Residual time series and histogram for one forecast."""
    resid = y_true - y_pred

    fig, axes = plt.subplots(1, 2, figsize=figsize)

    resid.plot(ax=axes[0])
    axes[0].axhline(0, color="black", linewidth=0.8)
    axes[0].set_title(f"Residuals over time - {name}")
    axes[0].set_ylabel("Actual - forecast")

    resid.plot(kind="hist", bins=40, ax=axes[1])
    axes[1].set_title(f"Residual distribution - {name}")
    axes[1].set_xlabel("Actual - forecast")

    fig.tight_layout()
    return fig
