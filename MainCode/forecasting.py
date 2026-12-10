"""Windowing and forecasting helpers shared by training and prediction."""

import logging

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from scalers import inverse_transform_frame

logger = logging.getLogger(__name__)

DATE_COL = "Date"
WIND_DIRECTION_COL = "DWD"
DEFAULT_STEP = pd.Timedelta(hours=1)
PREDICT_BATCH_SIZE = 1024


def create_windows(frame, look_back, date_col=DATE_COL):
    """Turn a scaled frame into sliding windows.

    ``inputs[i]`` holds ``look_back`` consecutive rows and ``targets[i]``
    the row that follows them; ``target_dates[i]`` is the date of
    ``targets[i]``.

    Returns:
        ``(inputs, targets, feature_names, target_dates)``.
    """
    frame = frame.reset_index(drop=True)
    numeric = frame.drop(columns=[date_col])
    values = numeric.to_numpy(dtype=np.float32)
    n_features = values.shape[1]
    target_dates = frame[date_col].iloc[look_back:].reset_index(drop=True)

    if len(values) <= look_back:
        inputs = np.empty((0, look_back, n_features), dtype=np.float32)
        targets = np.empty((0, n_features), dtype=np.float32)
    else:
        windows = sliding_window_view(values, look_back, axis=0)
        inputs = np.ascontiguousarray(windows[:-1].transpose(0, 2, 1))
        targets = values[look_back:]
    return inputs, targets, numeric.columns.tolist(), target_dates


def align_columns(frame, columns, date_col=DATE_COL):
    """Return ``frame`` with exactly the model's columns, in its order.

    Raises:
        ValueError: if a column the model was trained on is missing.
    """
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(
            f"Input data is missing columns required by the model: {missing}"
        )
    return frame[columns + [date_col]]


def final_window(frame, look_back, date_col=DATE_COL):
    """Return the last ``look_back`` scaled rows and the last date."""
    numeric = frame.drop(columns=[date_col])
    window = numeric.to_numpy(dtype=np.float32)[-look_back:]
    return window, frame[date_col].iloc[-1]


def infer_time_step(dates, default=DEFAULT_STEP):
    """Return the typical spacing between consecutive dates."""
    step = pd.Series(dates).diff().median()
    return default if pd.isna(step) else step


def autoregressive_forecast(
    model, last_window, steps, columns, fitted_scalers, groups
):
    """Predict ``steps`` rows ahead, feeding each prediction back in."""
    predictions = []
    window = last_window.copy()
    for _ in range(steps):
        next_row = model.predict_on_batch(window[np.newaxis, :, :])[0]
        predictions.append(next_row)
        window = np.vstack([window[1:], next_row])
    return inverse_transform_frame(
        np.array(predictions), columns, fitted_scalers, groups
    )


def forecast_from_frame(
    model,
    scaled_frame,
    steps,
    columns,
    fitted_scalers,
    groups,
    look_back,
    date_col=DATE_COL,
):
    """Forecast ``steps`` rows after the end of ``scaled_frame``.

    Returns:
        A dataframe in physical units with a ``date_col`` column holding
        the forecast timestamps.

    Raises:
        ValueError: if the frame has fewer than ``look_back`` rows.
    """
    if len(scaled_frame) < look_back:
        raise ValueError(
            f"Need at least {look_back} rows to forecast, "
            f"got {len(scaled_frame)}."
        )

    tail_dates = scaled_frame[date_col].iloc[-look_back:]
    if tail_dates.diff().dropna().nunique() > 1:
        logger.warning(
            "The last %d rows are not evenly spaced in time (gaps or "
            "dropped rows); the forecast may be less reliable.",
            look_back,
        )

    window, last_date = final_window(scaled_frame, look_back, date_col)
    df_future = autoregressive_forecast(
        model, window, steps, columns, fitted_scalers, groups
    )
    step = infer_time_step(scaled_frame[date_col])
    future_dates = [last_date + step * i for i in range(1, steps + 1)]
    df_future.insert(0, date_col, future_dates)
    return df_future


def predict_in_real_units(
    model,
    inputs,
    targets,
    columns,
    fitted_scalers,
    groups,
    batch_size=PREDICT_BATCH_SIZE,
):
    """Predict ``inputs`` and return (true, predicted) in physical units."""
    predicted = model.predict(inputs, batch_size=batch_size, verbose=0)
    df_pred = inverse_transform_frame(
        predicted, columns, fitted_scalers, groups
    )
    df_true = inverse_transform_frame(
        targets, columns, fitted_scalers, groups
    )
    return df_true, df_pred
