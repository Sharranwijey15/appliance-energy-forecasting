"""
Feature-based machine-learning models.

XGBoost is used where available, with scikit-learn's
HistGradientBoostingRegressor as a fallback so the pipeline runs even
without the extra dependency.
"""

import numpy as np
import pandas as pd

from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance

try:
    from xgboost import XGBRegressor
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False


def fit_feature_model(X_train, y_train, random_state=0, use_xgboost=True,
                      n_estimators=500, learning_rate=0.05, max_depth=6):
    """
    Fit a gradient boosting model on the feature table.

    Returns
    -------
    (model, name) where name records which implementation was used.
    """
    if use_xgboost and XGBOOST_AVAILABLE:
        model = XGBRegressor(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            max_depth=max_depth,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=random_state,
            n_jobs=-1,
        )
        name = "XGBoost"
    else:
        model = HistGradientBoostingRegressor(
            max_iter=n_estimators,
            learning_rate=learning_rate,
            max_depth=max_depth,
            random_state=random_state,
        )
        name = "HistGradientBoosting"

    model.fit(X_train, y_train)

    return model, name


def forecast_feature_model(model, X_test, index, name="feature_model"):
    """Predict for a feature table and return a named Series."""
    return pd.Series(model.predict(X_test), index=index, name=name)


def get_feature_importance(model, feature_names, X_val=None, y_val=None,
                           random_state=0, n_repeats=5):
    """
    Feature importance.

    Uses the model's built-in importance where available. If validation
    data are supplied, permutation importance is computed instead, which
    is more reliable because it measures the effect on predictions rather
    than how often a feature was used for splitting.
    """
    if X_val is not None and y_val is not None:
        result = permutation_importance(
            model, X_val, y_val,
            n_repeats=n_repeats,
            random_state=random_state,
            n_jobs=-1,
        )
        importance = result.importances_mean
        method = "permutation"
    else:
        importance = getattr(model, "feature_importances_", None)

        if importance is None:
            raise ValueError(
                "Model has no feature_importances_; supply X_val and y_val "
                "to compute permutation importance instead."
            )
        method = "built-in"

    df = (
        pd.DataFrame({"feature": feature_names, "importance": importance})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )

    df.attrs["method"] = method

    return df


def importance_by_group(importance_df, groups):
    """
    Aggregate feature importance into the groups defined in features.py.
    """
    rows = []

    for group_name, members in groups.items():
        subset = importance_df[importance_df["feature"].isin(members)]

        rows.append({
            "group": group_name,
            "n_features": len(members),
            "total_importance": subset["importance"].sum(),
            "mean_importance": subset["importance"].mean() if len(subset) else 0.0,
        })

    out = pd.DataFrame(rows).sort_values("total_importance", ascending=False)

    total = out["total_importance"].sum()
    if total > 0:
        out["share"] = out["total_importance"] / total

    return out.reset_index(drop=True)
