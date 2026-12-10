"""Plot helpers. Every figure is also saved under ``plots/``."""

from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt

PLOTS_DIR = Path(__file__).with_name("plots")


def _save_and_show(figure, filename, show):
    """Save ``figure`` to the plots directory, optionally display it."""
    PLOTS_DIR.mkdir(exist_ok=True)
    figure.savefig(PLOTS_DIR / filename, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(figure)


def _format_date_axis(axis):
    """Use compact, automatically spaced date labels on ``axis``."""
    locator = mdates.AutoDateLocator()
    axis.xaxis.set_major_locator(locator)
    axis.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))


def plot_loss_history(history, filename="loss.png", show=True):
    """Plot training (and validation) loss per epoch."""
    figure, axis = plt.subplots(figsize=(10, 5))
    axis.plot(history.history["loss"], label="Train Loss")
    if "val_loss" in history.history:
        axis.plot(history.history["val_loss"], label="Validation Loss")
    axis.set_title("LSTM Training Loss (Adam)")
    axis.set_xlabel("Epoch")
    axis.set_ylabel("MSE Loss")
    axis.legend()
    axis.grid(True)
    _save_and_show(figure, filename, show)


def plot_true_vs_pred(
    df_true,
    df_pred,
    dates=None,
    title_prefix="Validation",
    filename="validation.png",
    show=True,
):
    """Plot true and predicted values, one subplot per column."""
    columns = df_true.columns.tolist()
    figure, axes = plt.subplots(
        len(columns), 1, figsize=(14, 3 * len(columns)), squeeze=False
    )
    x_values = dates if dates is not None else df_true.index
    for axis, column in zip(axes[:, 0], columns):
        axis.plot(
            x_values,
            df_true[column].values,
            label=f"{column} (True)",
            color="blue",
        )
        axis.plot(
            x_values,
            df_pred[column].values,
            label=f"{column} (Pred)",
            color="red",
            alpha=0.8,
        )
        axis.set_title(f"{title_prefix} - {column}")
        axis.legend()
        axis.grid(True)
        if dates is not None:
            _format_date_axis(axis)
    figure.tight_layout()
    _save_and_show(figure, filename, show)


def plot_forecast(
    df_future, date_col="Date", filename="forecast.png", show=True
):
    """Plot the forecast, one subplot per predicted variable."""
    columns = [col for col in df_future.columns if col != date_col]
    figure, axes = plt.subplots(
        len(columns),
        1,
        figsize=(14, 2.5 * len(columns)),
        sharex=True,
        squeeze=False,
    )
    for axis, column in zip(axes[:, 0], columns):
        axis.plot(
            df_future[date_col], df_future[column], marker="o", color="red"
        )
        axis.set_title(f"Forecast - {column}")
        axis.grid(True)
        _format_date_axis(axis)
    figure.tight_layout()
    _save_and_show(figure, filename, show)
