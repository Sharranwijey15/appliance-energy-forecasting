"""
Run the full appliance energy forecasting pipeline.

Usage:
    python scripts/run_pipeline.py
    python scripts/run_pipeline.py --grid-search
    python scripts/run_pipeline.py --skip-foundation

Options:
    --grid-search       Run the full SARIMAX AIC grid search over
                        p in [0,6], d in [0,2], q in [0,6], then a seasonal
                        search over P, D, Q in {0,1}. Takes several minutes.
                        Without this flag the pipeline reuses the saved
                        selection from Notebook 04, or a default order.
    --skip-foundation   Skip the foundation model. Use this if
                        chronos-forecasting is not installed or there is no
                        internet connection for the model weights.
    --force-download    Re-download the raw data even if already cached.
"""

import sys
import argparse
from pathlib import Path

# Make src/ importable when running the script directly
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from appliance_energy.pipeline import run_pipeline


def main():
    parser = argparse.ArgumentParser(
        description="Appliance energy forecasting pipeline",
    )
    parser.add_argument(
        "--grid-search",
        action="store_true",
        help="run the full SARIMAX AIC grid search (slow)",
    )
    parser.add_argument(
        "--skip-foundation",
        action="store_true",
        help="skip the foundation model",
    )
    parser.add_argument(
        "--force-download",
        action="store_true",
        help="re-download the raw data",
    )
    parser.add_argument(
        "--foundation-model",
        default=None,
        help="Hugging Face model id, e.g. amazon/chronos-bolt-base",
    )
    parser.add_argument(
        "--sarimax-maxiter",
        type=int,
        default=100,
        help="optimiser iterations for the SARIMAX fit (default 100)",
    )

    args = parser.parse_args()

    run_pipeline(
        force_download=args.force_download,
        run_grid_search=args.grid_search,
        skip_foundation=args.skip_foundation,
        foundation_model=args.foundation_model,
        sarimax_maxiter=args.sarimax_maxiter,
    )


if __name__ == "__main__":
    main()
