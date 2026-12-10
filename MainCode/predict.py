"""Forecast ahead with a previously trained model, without retraining.

Usage:
    python predict.py [path/to/recent_data.csv] [--steps 24]

The CSV must have the same columns as athens.csv. The forecast starts
right after its last row. Run main.py first to train and save the model.
"""

import argparse
import logging
import sys
from pathlib import Path

from file_handler import load_data, resolve_data_file
from forecasting import (
    DATE_COL,
    WIND_DIRECTION_COL,
    align_columns,
    forecast_from_frame,
)
from model_io import ARTIFACTS_DIR, load_artifacts
from scalers import add_wind_sincos, transform_frame

DEFAULT_STEPS = 24
# Only the last look_back rows feed the model; keep a margin for rows
# that get dropped (e.g. unknown wind direction) and for step detection.
RECENT_ROWS_FACTOR = 4
FORECAST_PATH = Path(__file__).with_name("forecast.csv")

logger = logging.getLogger(__name__)


def predict(csv_path, artifacts_dir=ARTIFACTS_DIR, steps=DEFAULT_STEPS):
    """Return a forecast dataframe (physical units) for ``steps`` ahead."""
    bundle = load_artifacts(artifacts_dir)

    df = load_data(csv_path, date_col=DATE_COL)
    df = add_wind_sincos(df, wind_col=WIND_DIRECTION_COL)
    df = df.tail(bundle.look_back * RECENT_ROWS_FACTOR)
    scaled = transform_frame(df, bundle.scalers, bundle.groups, DATE_COL)
    scaled = align_columns(scaled, bundle.columns, DATE_COL)

    return forecast_from_frame(
        bundle.model,
        scaled,
        steps,
        bundle.columns,
        bundle.scalers,
        bundle.groups,
        bundle.look_back,
        DATE_COL,
    )


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Forecast with the saved weather model."
    )
    parser.add_argument(
        "file_path",
        nargs="?",
        default=None,
        help="CSV with recent data. Uses athens.csv when omitted.",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=DEFAULT_STEPS,
        help=f"Number of steps to forecast (default {DEFAULT_STEPS}).",
    )
    parser.add_argument(
        "--artifacts-dir",
        default=str(ARTIFACTS_DIR),
        help="Folder with the saved model (default: ./artifacts).",
    )
    parser.add_argument(
        "--output",
        default=str(FORECAST_PATH),
        help="Where to write the forecast CSV (default: ./forecast.csv).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    arguments = parse_args()
    try:
        forecast = predict(
            resolve_data_file(arguments.file_path),
            artifacts_dir=arguments.artifacts_dir,
            steps=arguments.steps,
        )
    except Exception:
        logger.exception("Prediction failed")
        sys.exit(1)

    forecast.to_csv(arguments.output, index=False)
    print(forecast.to_string(index=False))
    logger.info("Forecast saved to %s", arguments.output)
