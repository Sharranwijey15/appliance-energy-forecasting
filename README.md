# Appliance Energy Forecasting

Time-series forecasting case study for **7PAM2032 Assignment 2**.

This repository forecasts short-term household appliance energy use and
tests whether increasingly complex models improve on simple benchmarks.

## Dataset

**Appliances Energy Prediction** (UCI Machine Learning Repository).

- Target: `Appliances`, household appliance energy use in Wh
- Sampling: every 10 minutes, January to May 2016
- Covariates: light energy use, indoor temperature (`T1`-`T9`) and
  humidity (`RH_1`-`RH_9`) sensors, and outdoor weather (`T_out`,
  `Press_mm_hg`, `RH_out`, `Windspeed`, `Visibility`, `Tdewpoint`)

The 10-minute data are resampled to hourly means, giving 3,290
observations.

## Forecasting task

| Item | Choice |
|---|---|
| Forecast horizon | 24 hours |
| Test period | final 14 days (336 hours) |
| Evaluation | MAE, RMSE, MASE, Bias |

The horizon and the test period are reconciled with **rolling-origin
evaluation**: the test period is split into 14 consecutive 24 hour
blocks, and at each origin the model sees only the data available up to
that point. No prediction is ever more than 24 hours ahead of its origin.

## Models

1. **Benchmarks** - mean, naive, daily seasonal naive (lag 24), weekly
   seasonal naive (lag 168), drift
2. **SARIMAX** - order selected by an AIC grid search over
   p = [0,6], d = [0,2], q = [0,6], followed by a seasonal search over
   P, D, Q in {0,1} with m = 24
3. **Feature-based model** - XGBoost on lag, rolling, calendar and
   weather features
4. **Foundation model** - Chronos-2, used zero-shot with no fine-tuning
   and no covariates

## Installation

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The foundation model needs a recent version of `chronos-forecasting`:

```bash
pip install -U chronos-forecasting
```

Model weights (about 200 MB) are downloaded from Hugging Face the first
time the pipeline is loaded, and cached locally afterwards. This needs an
internet connection but happens only once.

## Running the analysis

Download and prepare the data:

```bash
python scripts/download_data.py
```

Run the full pipeline:

```bash
python scripts/run_pipeline.py
```

Options:

```bash
python scripts/run_pipeline.py --grid-search        # full AIC search, slower
python scripts/run_pipeline.py --skip-foundation    # skip Chronos
python scripts/run_pipeline.py --sarimax-maxiter 50 # faster SARIMAX fit
```

Without `--grid-search` the pipeline reuses the specification selected in
Notebook 04 and saved to `outputs/metrics/sarimax_selected_model.csv`.

Re-score saved forecasts without refitting anything:

```bash
python scripts/evaluate_models.py
```

## Outputs

```text
outputs/forecasts/all_forecasts.csv       actual values and every forecast
outputs/metrics/model_comparison.csv      MAE, RMSE, MASE, Bias per model
outputs/figures/                          all generated figures
reports/figures/                          the figures used in the report
```

## Notebooks

Run in order. Later notebooks read files saved by earlier ones.

| Notebook | Content |
|---|---|
| 01_data_download_and_cleaning | Download, timestamp parsing, resampling, initial plots |
| 02_exploratory_analysis | STL decomposition, ADF tests, ACF/PACF, differencing |
| 03_benchmark_models | Benchmark forecasts and error analysis |
| 04_sarimax_models | AIC grid search, residual diagnostics, forecast intervals |
| 05_feature_based_models | Feature engineering, XGBoost, ablation study |
| 06_foundation_model | Chronos-2 zero-shot forecasting |
| 07_model_comparison | Final comparison, significance testing, report figures |

## Repository structure

```text
appliance-energy-forecasting/
├── README.md
├── requirements.txt
├── .gitignore
├── data/                      not committed, rebuilt by the pipeline
│   ├── raw/
│   ├── interim/
│   └── processed/
├── notebooks/
├── src/appliance_energy/
│   ├── config.py              paths and constants
│   ├── data.py                download, clean, resample
│   ├── features.py            lag, rolling and calendar features
│   ├── evaluation.py          metrics, diagnostics, significance tests
│   ├── plotting.py            forecast and error plots
│   ├── pipeline.py            end-to-end run
│   └── models/
│       ├── benchmarks.py
│       ├── sarimax.py
│       ├── feature_models.py
│       └── foundation.py
├── scripts/
│   ├── download_data.py
│   ├── make_features.py
│   ├── run_pipeline.py
│   └── evaluate_models.py
├── outputs/
│   ├── figures/
│   ├── forecasts/
│   ├── metrics/
│   └── model_objects/
├── reports/
└── tests/
```

## Data leakage

Lag and rolling features are built so that no feature uses information
unavailable at the forecast origin. `make_feature_table` takes a
`min_lag` argument that controls this:

- `min_lag=24` (the forecast horizon) gives a **true forecast**. Every
  lag is at least 24 hours old, so when forecasting hours t+1 to t+24
  from origin t, the value at t+h-24 has always already been observed.
- `min_lag=1` gives a **conditional forecast**. Short lags and realised
  sensor readings are used, neither of which would be known in advance.

Both are reported in Notebook 05. The gap between them is the value of
information that would not be available operationally.

Indoor temperature and humidity are excluded from the true forecast
because they are measurements, not predictions. Outdoor weather is
retained on the assumption that a weather forecast would be available.

## Tests

```bash
pytest
```

The tests run on small synthetic series, so they work from a fresh clone
with no download. They cover forecast lengths, MASE behaviour, that lag
features do not use future target values, and that the rolling-origin
scheme does not leak.

## Notes

- Random seeds are set in `config.py` (`RANDOM_STATE = 0`).
- All constants live in `config.py`, so the notebooks, scripts and
  pipeline cannot disagree about the split point or the horizon.
- `rmse` is computed with numpy rather than
  `sklearn.metrics.mean_squared_error(squared=False)`, because that
  argument was removed in scikit-learn 1.6.
