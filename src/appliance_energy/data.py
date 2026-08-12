"""
Data loading and preparation for the Appliances Energy Prediction dataset.

Pipeline:
    download_raw_data()  -> saves the original 10-minute UCI CSV
    load_raw_data()      -> reads the raw CSV with a datetime index
    resample_to_hourly() -> bins the 10-minute data to hourly means
    prepare_data()       -> runs the full download -> clean -> resample chain
"""

import pandas as pd

from appliance_energy import config


def download_raw_data(force=False):
    """
    Download the original 10-minute UCI CSV to data/raw/.

    Parameters
    ----------
    force : bool
        If True, re-download even when the file already exists.

    Returns
    -------
    Path to the raw CSV file.
    """
    config.make_output_dirs()

    if config.RAW_FILE.exists() and not force:
        print(f"Raw file already present: {config.RAW_FILE}")
        return config.RAW_FILE

    print(f"Downloading data from {config.DATA_URL} ...")
    df = pd.read_csv(config.DATA_URL)
    df.to_csv(config.RAW_FILE, index=False)
    print(f"Saved raw data to {config.RAW_FILE}")

    return config.RAW_FILE


def load_raw_data():
    """
    Read the raw 10-minute CSV and return a cleaned DataFrame.

    Steps:
        - parse the 'date' column to datetime and set as index
        - sort by time
        - coerce all columns to numeric
        - drop rows with a missing target value
    """
    df = pd.read_csv(config.RAW_FILE)

    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("date").sort_index()

    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=[config.TARGET])

    return df


def set_hourly_frequency(df):
    """
    Attach an explicit hourly frequency to a DatetimeIndex.

    statsmodels emits a ValueWarning for every model it fits when the
    index has no frequency set, because it then has to infer one. Setting
    it once here keeps the SARIMAX grid search output readable.

    If the index has gaps the frequency cannot be set, so the DataFrame is
    returned unchanged and a message is printed.
    """
    if len(df) < 3:
        # infer_freq needs at least three timestamps
        return df

    try:
        inferred = pd.infer_freq(df.index)
    except ValueError:
        inferred = None

    if inferred is None:
        print("Warning: the index is not evenly spaced, so no frequency was set.")
        return df

    return df.asfreq(inferred)


def resample_to_hourly(df):
    """
    Resample 10-minute data to hourly means.

    Small gaps created by resampling are filled with time-based
    interpolation, then any remaining incomplete rows are dropped.
    """
    hourly = df.resample("h").mean()
    hourly = hourly.interpolate("time")
    hourly = hourly.dropna()
    hourly = set_hourly_frequency(hourly)

    return hourly


def prepare_data(force_download=False):
    """
    Full data preparation chain.

    Downloads the raw data if needed, cleans it, resamples to hourly,
    saves the hourly file to data/processed/, and returns the hourly
    DataFrame.
    """
    download_raw_data(force=force_download)

    raw = load_raw_data()
    print("Raw 10-minute data shape:", raw.shape)

    hourly = resample_to_hourly(raw)
    print("Hourly data shape:", hourly.shape)

    hourly.to_csv(config.HOURLY_FILE)
    print(f"Saved hourly data to {config.HOURLY_FILE}")

    return hourly


def load_hourly_data():
    """
    Load the processed hourly dataset if it exists,
    otherwise build it from scratch with prepare_data().
    """
    if config.HOURLY_FILE.exists():
        hourly = pd.read_csv(
            config.HOURLY_FILE,
            index_col="date",
            parse_dates=True,
        )
        return set_hourly_frequency(hourly)

    return prepare_data()
