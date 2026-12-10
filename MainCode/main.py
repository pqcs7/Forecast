"""Train an LSTM weather model on the Athens dataset and forecast ahead.

Usage:
    python main.py [path/to/data.csv] [--defaults] [--artifacts-dir DIR]

Without a path, the local athens.csv is used (downloaded if missing).
Without ``--defaults`` the scaler for every parameter is asked in the
terminal. The trained model and scalers are saved so that predict.py can
forecast later without retraining.
"""

import argparse
import logging
import sys
from pathlib import Path

from file_handler import load_data, resolve_data_file, split_by_date_masks
from forecasting import (
    DATE_COL,
    WIND_DIRECTION_COL,
    create_windows,
    forecast_from_frame,
    predict_in_real_units,
)
from model_io import ARTIFACTS_DIR, save_artifacts
from plotting import plot_forecast, plot_loss_history, plot_true_vs_pred
from scalers import (
    ColumnGroups,
    add_wind_sincos,
    fit_and_transform_scalers,
    prompt_for_scalers,
)
from train_model import train_model

LOOK_BACK = 21
EPOCHS = 40
BATCH_SIZE = 32
FORECAST_STEPS = 24

LOG_PATH = Path(__file__).with_name("forecast.log")
FORECAST_PATH = Path(__file__).with_name("forecast.csv")


def configure_logging():
    """Log everything to forecast.log and warnings to the terminal."""
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.WARNING)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[
            logging.FileHandler(LOG_PATH, encoding="utf-8"),
            console_handler,
        ],
    )


def main(file_path=None, use_defaults=False, artifacts_dir=ARTIFACTS_DIR):
    """Run the full pipeline and return a dictionary of results."""
    log = logging.getLogger(__name__)
    groups = ColumnGroups()

    df = load_data(resolve_data_file(file_path), date_col=DATE_COL)
    df = add_wind_sincos(df, wind_col=WIND_DIRECTION_COL)

    masks = split_by_date_masks(df, date_col=DATE_COL)
    train_mask, val_mask, test_mask = masks
    log.info(
        "Total rows: %d, Train: %d, Val: %d, Test: %d",
        len(df),
        train_mask.sum(),
        val_mask.sum(),
        test_mask.sum(),
    )

    config = prompt_for_scalers(interactive=not use_defaults)
    train_s, val_s, test_s, scalers = fit_and_transform_scalers(
        df, masks, config, groups, date_col=DATE_COL
    )

    x_train, y_train, columns, _ = create_windows(train_s, LOOK_BACK)
    x_val, y_val, _, val_dates = create_windows(val_s, LOOK_BACK)
    x_test, y_test, _, _ = create_windows(test_s, LOOK_BACK)

    if len(x_train) == 0:
        raise ValueError("Training set too small for the chosen look_back.")
    if len(x_test) == 0:
        raise ValueError("Test set too small for the chosen look_back.")
    if len(x_val) == 0:
        log.warning(
            "Validation set too small for windowing; early stopping will "
            "monitor the training loss instead."
        )

    model, history = train_model(
        x_train,
        y_train,
        x_val,
        y_val,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
    )

    # Save before showing any (blocking) plot so the model is never lost.
    save_artifacts(artifacts_dir, model, scalers, columns, groups, LOOK_BACK)
    plot_loss_history(history)

    # Test metrics are reported in physical units (degC, %, hPa, mm, ...).
    df_true_test, df_pred_test = predict_in_real_units(
        model, x_test, y_test, columns, scalers, groups
    )
    errors = df_pred_test - df_true_test
    mae_per_param = errors.abs().mean()
    mse_per_param = (errors ** 2).mean()
    log.info("Test metrics per variable (physical units):")
    for column in columns:
        log.info(
            "  %s: MAE=%.4f MSE=%.4f",
            column,
            mae_per_param[column],
            mse_per_param[column],
        )

    results = {
        "columns": columns,
        "mae_per_param_test": mae_per_param,
        "mse_per_param_test": mse_per_param,
        "history": history,
    }

    if len(x_val) > 0:
        df_true_val, df_pred_val = predict_in_real_units(
            model, x_val, y_val, columns, scalers, groups
        )
        plot_true_vs_pred(
            df_true_val,
            df_pred_val,
            dates=val_dates,
            title_prefix="Validation",
        )
        results.update(
            {"df_true_val": df_true_val, "df_pred_val": df_pred_val}
        )
    else:
        log.info("No validation windows to plot.")

    # Forecast from the most recent data available.
    source = next(
        (frame for frame in (test_s, val_s) if len(frame) >= LOOK_BACK),
        None,
    )
    if source is None:
        log.warning("Not enough recent data to create a forecast.")
        return results

    df_future = forecast_from_frame(
        model,
        source,
        FORECAST_STEPS,
        columns,
        scalers,
        groups,
        LOOK_BACK,
        DATE_COL,
    )
    df_future.to_csv(FORECAST_PATH, index=False)
    log.info("Forecast saved to %s", FORECAST_PATH)
    plot_forecast(df_future, date_col=DATE_COL)

    results["df_future"] = df_future
    return results


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Train and run the weather forecasting model."
    )
    parser.add_argument(
        "file_path",
        nargs="?",
        default=None,
        help="Path to the CSV data file. Uses athens.csv when omitted "
        "(downloaded if it does not exist).",
    )
    parser.add_argument(
        "--defaults",
        action="store_true",
        help="Use the default scaler for every parameter without asking.",
    )
    parser.add_argument(
        "--artifacts-dir",
        default=str(ARTIFACTS_DIR),
        help="Where to save the trained model (default: ./artifacts).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    configure_logging()
    arguments = parse_args()
    try:
        main(
            arguments.file_path,
            use_defaults=arguments.defaults,
            artifacts_dir=arguments.artifacts_dir,
        )
    except Exception:
        logging.getLogger(__name__).exception("Forecast application failed")
        sys.exit(1)
