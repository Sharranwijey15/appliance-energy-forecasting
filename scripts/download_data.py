"""
Download and prepare the Appliances Energy Prediction dataset.

Downloads the raw 10-minute CSV from UCI, resamples it to hourly, and
saves the result to data/processed/.

Usage:
    python scripts/download_data.py
    python scripts/download_data.py --force
"""

import sys
import argparse
from pathlib import Path

# Make src/ importable when running the script directly
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from appliance_energy.data import prepare_data


def main():
    parser = argparse.ArgumentParser(
        description="Download and prepare the appliance energy data",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="re-download even if the raw file is already cached",
    )

    args = parser.parse_args()

    prepare_data(force_download=args.force)


if __name__ == "__main__":
    main()
