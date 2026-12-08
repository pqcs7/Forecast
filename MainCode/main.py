import numpy as np
import pandas as pd
import argparse
import logging
import sys
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

from file_handler import *
from plotting import plot_true_vs_pred
from scalers import add_wind_sincos, fit_and_transform_scalers, get_default_scalers
from train_model import train_model


def configure_logging():
    log_path = Path(__file__).with_name("forecast.log")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[logging.FileHandler(log_path, encoding="utf-8")],
    )
    return logging.getLogger(__name__)


def create_dataset_multi_from_df(df_subset, look_back, date_col="Date"):
    if date_col in df_subset.columns:
        df_num = df_subset.drop(columns=[date_col]).reset_index(drop=True)
        target_dates = (
            df_subset[date_col]
            .reset_index(drop=True)
            .iloc[look_back:]
            .reset_index(drop=True)
        )
    else:
        df_num = df_subset.reset_index(drop=True)
        target_dates = None
    arr = df_num.values.astype(np.float32)
    X, y = [], []
    for i in range(len(arr) - look_back):
        X.append(arr[i:i + look_back])
        y.append(arr[i + look_back])
    return np.array(X), np.array(y), df_num.columns.tolist(), target_dates


def inverse_transform_predictions(
    y_scaled,
    df_columns,
    fitted_scalers,
    temp_cols,
    rh_cols,
    prs_cols,
    rain_col,
    wind_cols,
):
    df_pred_scaled = pd.DataFrame(y_scaled, columns=df_columns)
    df_pred = df_pred_scaled.copy()
    df_pred[temp_cols] = fitted_scalers["temp"].inverse_transform(df_pred[temp_cols])
    df_pred[rh_cols] = fitted_scalers["rh"].inverse_transform(df_pred[rh_cols])
    df_pred[prs_cols] = fitted_scalers["prs"].inverse_transform(df_pred[prs_cols])
    rain_values = fitted_scalers["rain"].inverse_transform(df_pred[[rain_col]])[:, 0]
    if fitted_scalers["rain_mode"] == "log1p":
        df_pred[rain_col] = np.expm1(rain_values)
    else:
        df_pred[rain_col] = rain_values
    df_pred[wind_cols] = fitted_scalers["wind"].inverse_transform(df_pred[wind_cols])
    return df_pred


def autoregressive_forecast(
    model,
    last_window_scaled,
    steps,
    fitted_scalers,
    df_columns,
    temp_cols,
    rh_cols,
    prs_cols,
    rain_col,
    wind_cols,
):
    predictions_scaled = []
    current_window = last_window_scaled.copy()
    for _ in range(steps):
        next_scaled = model.predict(current_window[np.newaxis, :, :], verbose=0)[0]
        predictions_scaled.append(next_scaled)
        current_window = np.vstack([current_window[1:], next_scaled])
    df_future_scaled = pd.DataFrame(predictions_scaled, columns=df_columns)
    return inverse_transform_predictions(
        df_future_scaled.values,
        df_columns,
        fitted_scalers,
        temp_cols,
        rh_cols,
        prs_cols,
        rain_col,
        wind_cols,
    )


def main(file_path):
    configure_logging()
    log = logging.getLogger(__name__)
    temp_cols = ["T_mean", "T_max", "T_min"]
    rh_cols = ["RH_mean", "RH_max", "RH_min"]
    prs_cols = ["Prs_mean", "Prs_max", "Prs_min"]
    rain_col = "Ac_R"
    wind_cols = ["WS_mean", "WG"]

    df = load_data(file_path, date_col="Date")
    df = add_wind_sincos(df, wind_col="DWD")

    train_mask, test_mask, val_mask = split_by_date_masks(df, date_col="Date")
    log.info(
        f"Total rows: {len(df)}, Train: {train_mask.sum()}, "
        f"Test: {test_mask.sum()}, Val: {val_mask.sum()}"
    )

    config = get_default_scalers()
    train_scaled, test_scaled, val_scaled, fitted_scalers = fit_and_transform_scalers(
        df,
        train_mask,
        test_mask,
        val_mask,
        config,
        temp_cols=temp_cols,
        rh_cols=rh_cols,
        prs_cols=prs_cols,
        rain_col=rain_col,
        wind_cols=wind_cols,
        date_col="Date",
    )

    look_back = 21
    X_train, y_train, columns, _ = create_dataset_multi_from_df(
        train_scaled, look_back=look_back, date_col="Date"
    )
    X_test, y_test, _, test_target_dates = create_dataset_multi_from_df(
        test_scaled, look_back=look_back, date_col="Date"
    )
    X_val, y_val, _, val_target_dates = create_dataset_multi_from_df(
        val_scaled, look_back=look_back, date_col="Date"
    )

    if len(X_train) == 0:
        raise ValueError("Training set too small for the chosen look_back.")
    if len(X_test) == 0:
        raise ValueError("Test set too small for the chosen look_back.")
    if len(X_val) == 0:
        log.warning(
            "Warning: Validation set too small for windowing; "
            "validation will be skipped in training."
        )

    model, history = train_model(
        X_train, y_train, X_test, y_test, epochs=40, batch_size=32
    )

    plt.figure(figsize=(10, 5))
    plt.plot(history.history["loss"], label="Train Loss")
    if "val_loss" in history.history:
        plt.plot(history.history["val_loss"], label="Validation Loss")
    plt.title("LSTM Training Loss (Adam)")
    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss")
    plt.legend()
    plt.grid(True)
    plt.show()

    y_pred_test = model.predict(X_test, verbose=0)
    mae_per_param_test = np.mean(np.abs(y_pred_test - y_test), axis=0)
    mse_per_param_test = np.mean((y_pred_test - y_test) ** 2, axis=0)

    results = {
        "columns": columns,
        "mae_per_param_test": mae_per_param_test,
        "mse_per_param_test": mse_per_param_test,
        "mae_total_test": np.mean(mae_per_param_test),
        "mse_total_test": np.mean(mse_per_param_test),
        "history": history,
    }

    log.info("Test MAE per variable:")
    for col, value in zip(columns, mae_per_param_test):
        log.info("  %s: %.4f", col, value)
    log.info("Total MAE (test): %.4f", results["mae_total_test"])

    if len(X_val) > 0:
        y_pred_val = model.predict(X_val, verbose=0)
        df_pred_val = inverse_transform_predictions(
            y_pred_val,
            columns,
            fitted_scalers,
            temp_cols,
            rh_cols,
            prs_cols,
            rain_col,
            wind_cols,
        )
        df_true_val = inverse_transform_predictions(
            y_val,
            columns,
            fitted_scalers,
            temp_cols,
            rh_cols,
            prs_cols,
            rain_col,
            wind_cols,
        )

        plot_true_vs_pred(
            df_true_val,
            df_pred_val,
            dates=val_target_dates,
            title_prefix="Validation",
        )

        results.update({"df_pred_val": df_pred_val, "df_true_val": df_true_val})
    else:
        log.info("No validation windows to plot.")

    last_window = X_val[-1] if len(X_val) > 0 else X_test[-1]
    forecast_hours = 24
    df_future = autoregressive_forecast(
        model,
        last_window,
        forecast_hours,
        fitted_scalers,
        columns,
        temp_cols,
        rh_cols,
        prs_cols,
        rain_col,
        wind_cols,
    )

    forecast_start = None
    if val_target_dates is not None and len(val_target_dates) > 0:
        last_target_date = val_target_dates.iloc[-1]
        forecast_start = last_target_date + pd.Timedelta(hours=1)
    elif test_target_dates is not None and len(test_target_dates) > 0:
        last_target_date = test_target_dates.iloc[-1]
        forecast_start = last_target_date + pd.Timedelta(hours=1)

    results["df_future"] = df_future

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train and run the weather forecasting model.")
    parser.add_argument(
        "file_path",
        nargs="?",
        default=None,
        help="Path to the CSV data file. Downloads athens.csv when omitted.",
    )
    args = parser.parse_args()

    log = configure_logging()
    try:
        file_path = args.file_path or download_file()
        main(file_path)
    except Exception:
        log.exception("Forecast application failed")
        sys.exit(1)
