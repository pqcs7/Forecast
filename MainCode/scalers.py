"""Feature engineering, scaler selection and (inverse) scaling helpers."""

import logging
import sys
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.preprocessing import (
    MinMaxScaler,
    PowerTransformer,
    QuantileTransformer,
    RobustScaler,
)

logger = logging.getLogger(__name__)

COMPASS_POINTS = [
    "N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
    "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW",
]
WIND_DIRECTION_DEGREES = {
    point: index * 22.5 for index, point in enumerate(COMPASS_POINTS)
}

# Parameters that are scaled with a single fitted scaler per column group.
GROUP_KEYS = ("temp", "rh", "prs", "wind")

SCALER_FACTORIES = {
    "PowerTransformer (Yeo-Johnson)": (
        lambda: PowerTransformer(method="yeo-johnson")
    ),
    "MinMaxScaler": MinMaxScaler,
    "QuantileTransformer (uniform)": (
        lambda: QuantileTransformer(
            output_distribution="uniform", random_state=42
        )
    ),
    "QuantileTransformer (normal)": (
        lambda: QuantileTransformer(
            output_distribution="normal", random_state=42
        )
    ),
    "RobustScaler": RobustScaler,
}

# Rain factories return a (transformation mode, scaler) tuple.
RAIN_FACTORIES = {"log1p + MinMaxScaler": lambda: ("log1p", MinMaxScaler())}
RAIN_FACTORIES.update(
    {
        name: (lambda factory=factory: ("none", factory()))
        for name, factory in SCALER_FACTORIES.items()
    }
)

# Prompt order and default choice for every parameter.
OPTIONS_BY_PARAMETER = {
    "temp": SCALER_FACTORIES,
    "rh": SCALER_FACTORIES,
    "prs": SCALER_FACTORIES,
    "rain": RAIN_FACTORIES,
    "wind": SCALER_FACTORIES,
}
DEFAULT_SCALER_NAMES = {
    "temp": "PowerTransformer (Yeo-Johnson)",
    "rh": "QuantileTransformer (uniform)",
    "prs": "QuantileTransformer (normal)",
    "rain": "log1p + MinMaxScaler",
    "wind": "RobustScaler",
}


@dataclass(frozen=True)
class ColumnGroups:
    """Names of the dataset columns that share a scaler."""

    temp: list = field(default_factory=lambda: ["T_mean", "T_max", "T_min"])
    rh: list = field(default_factory=lambda: ["RH_mean", "RH_max", "RH_min"])
    prs: list = field(
        default_factory=lambda: ["Prs_mean", "Prs_max", "Prs_min"]
    )
    wind: list = field(default_factory=lambda: ["WS_mean", "WG"])
    rain: str = "Ac_R"


def add_wind_sincos(df, wind_col="DWD"):
    """Replace a compass wind direction by its sine and cosine."""
    if wind_col not in df.columns:
        return df
    df = df.copy()
    degrees = df[wind_col].map(WIND_DIRECTION_DEGREES)
    unknown = int(degrees.isna().sum())
    if unknown:
        logger.warning(
            "%d rows have an unknown wind direction and will be dropped",
            unknown,
        )
    radians = np.deg2rad(degrees)
    df[f"{wind_col}_sin"] = np.sin(radians)
    df[f"{wind_col}_cos"] = np.cos(radians)
    return df.drop(columns=[wind_col])


def _choose_scaler_name(parameter, names, default):
    """Ask which scaler to use for ``parameter``; Enter keeps the default."""
    if not sys.stdin.isatty():
        return default
    ordered = [default] + [name for name in names if name != default]
    print(f"\nScaler for '{parameter}':")
    for number, name in enumerate(ordered, start=1):
        suffix = " (default)" if name == default else ""
        print(f"  {number}. {name}{suffix}")
    prompt = f"Choice [1-{len(ordered)}, Enter = default]: "
    while True:
        try:
            answer = input(prompt).strip()
        except EOFError:
            return default
        if not answer:
            return default
        if answer.isdigit() and 1 <= int(answer) <= len(ordered):
            return ordered[int(answer) - 1]
        print("Invalid choice, please try again.")


def prompt_for_scalers(interactive=True):
    """Return one scaler per parameter, chosen in the terminal.

    With ``interactive=False`` (or when no terminal is attached) the
    defaults are used. The ``rain`` entry is a (mode, scaler) tuple; all
    other entries are plain scalers.
    """
    config = {}
    for parameter, factories in OPTIONS_BY_PARAMETER.items():
        default = DEFAULT_SCALER_NAMES[parameter]
        if interactive:
            name = _choose_scaler_name(parameter, factories, default)
        else:
            name = default
        logger.info("Scaler for %s: %s", parameter, name)
        config[parameter] = factories[name]()
    return config


def _prepare_split(df, mask, date_col):
    """Select a split, coerce features to numbers and drop invalid rows.

    Dates stay attached to their rows, so dropping rows can never shift
    them relative to the data. With ``mask=None`` all rows are used.
    """
    part = df if mask is None else df.loc[mask]
    numeric = part.drop(columns=[date_col]).apply(
        pd.to_numeric, errors="coerce"
    )
    numeric[date_col] = part[date_col]
    return numeric.dropna().reset_index(drop=True)


def _transform_columns(scaler, columns, frame, transform=None):
    """Apply an already fitted ``scaler`` to ``columns`` of ``frame``."""
    values = frame[columns]
    return scaler.transform(transform(values) if transform else values)


def _scale_columns(scaler, columns, frames, transform=None):
    """Fit ``scaler`` on the first frame and apply it to all of them."""
    train_values = frames[0][columns]
    scaler.fit(transform(train_values) if transform else train_values)
    for frame in frames:
        if not frame.empty:
            frame[columns] = _transform_columns(
                scaler, columns, frame, transform
            )


def fit_and_transform_scalers(df, masks, config, groups, date_col="Date"):
    """Scale the train, validation and test splits.

    Scalers are fitted on the training split only, so no information from
    the later splits leaks into the scaling.

    Args:
        df: Full dataframe including ``date_col``.
        masks: ``(train_mask, val_mask, test_mask)`` boolean masks.
        config: Scaler configuration from :func:`prompt_for_scalers`.
        groups: :class:`ColumnGroups` describing the columns to scale.
        date_col: Name of the date column.

    Returns:
        ``(train, val, test, fitted_scalers)``.
    """
    frames = [_prepare_split(df, mask, date_col) for mask in masks]

    for key in GROUP_KEYS:
        _scale_columns(config[key], getattr(groups, key), frames)

    rain_mode, rain_scaler = config["rain"]
    transform = np.log1p if rain_mode == "log1p" else None
    _scale_columns(rain_scaler, [groups.rain], frames, transform)

    fitted_scalers = {key: config[key] for key in GROUP_KEYS}
    fitted_scalers["rain"] = rain_scaler
    fitted_scalers["rain_mode"] = rain_mode
    train, val, test = frames
    return train, val, test, fitted_scalers


def transform_frame(df, fitted_scalers, groups, date_col="Date"):
    """Scale new data with already fitted scalers (nothing is refitted)."""
    frame = _prepare_split(df, None, date_col)
    if frame.empty:
        return frame
    for key in GROUP_KEYS:
        cols = getattr(groups, key)
        frame[cols] = _transform_columns(fitted_scalers[key], cols, frame)

    transform = np.log1p if fitted_scalers["rain_mode"] == "log1p" else None
    rain_cols = [groups.rain]
    frame[rain_cols] = _transform_columns(
        fitted_scalers["rain"], rain_cols, frame, transform
    )
    return frame


def inverse_transform_frame(values, columns, fitted_scalers, groups):
    """Convert scaled model values back to physical units."""
    frame = pd.DataFrame(values, columns=columns).astype("float64")
    for key in GROUP_KEYS:
        cols = getattr(groups, key)
        frame[cols] = fitted_scalers[key].inverse_transform(frame[cols])

    rain = fitted_scalers["rain"].inverse_transform(frame[[groups.rain]])
    rain = rain[:, 0]
    if fitted_scalers["rain_mode"] == "log1p":
        rain = np.expm1(rain)
    frame[groups.rain] = rain
    return frame
