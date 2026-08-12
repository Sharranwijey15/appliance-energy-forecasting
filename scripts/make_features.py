"""
Build the feature table and save it to data/processed/.

Usage:
    python scripts/make_features.py
    python scripts/make_features.py --min-lag 1
"""

import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from appliance_energy import config
from appliance_energy.data import load_hourly_data
from appliance_energy.features import make_feature_table, feature_groups


def main():
    parser = argparse.ArgumentParser(description="Build the feature table")
    parser.add_argument(
        "--min-lag",
        type=int,
        default=config.HORIZON,
        help=(
            "shortest lag allowed. Use the forecast horizon (default) for "
            "an origin-safe table, or 1 for a conditional one."
        ),
    )
    parser.add_argument("--include-sensors", action="store_true",
                        help="include indoor temperature and humidity")

    args = parser.parse_args()

    config.make_output_dirs()

    hourly = load_hourly_data()

    table = make_feature_table(
        hourly,
        target=config.TARGET,
        min_lag=args.min_lag,
        include_sensors=args.include_sensors,
        include_weather=True,
    )

    cols = [c for c in table.columns if c != config.TARGET]

    print(f"Feature table: {table.shape[0]} rows, {len(cols)} features")
    print(f"Shortest lag: {args.min_lag} hours")
    print()

    for name, members in feature_groups(cols).items():
        print(f"  {name:22s} {len(members):3d}")

    out = config.PROCESSED_DIR / f"features_minlag{args.min_lag}.csv"
    table.to_csv(out)

    print()
    print("Saved to", out)


if __name__ == "__main__":
    main()
