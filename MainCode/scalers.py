import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, PowerTransformer, QuantileTransformer, RobustScaler
import logging


logger = logging.getLogger(__name__)


def add_wind_sincos(df, wind_col="DWD"):
    wind_dir_map = {
        "N": 0, "NNE": 22.5, "NE": 45, "ENE": 67.5,
        "E": 90, "ESE": 112.5, "SE": 135, "SSE": 157.5,
        "S": 180, "SSW": 202.5, "SW": 225, "WSW": 247.5,
        "W": 270, "WNW": 292.5, "NW": 315, "NNW": 337.5
    }
    if wind_col in df.columns:
        df = df.copy()
        df["DWD_deg"] = df[wind_col].map(wind_dir_map)
        theta = np.deg2rad(df["DWD_deg"])
        df["DWD_sin"] = np.sin(theta)
        df["DWD_cos"] = np.cos(theta)
        df = df.drop(columns=[wind_col, "DWD_deg"])
    return df


def _select_option(parameter, options, default):
    default_choice = next(
        (choice for choice, (name, _) in enumerate(options, start=1) if name == default),
        1,
    )
    logger.info(
        "Using default scaler for %s: %s",
        parameter,
        options[default_choice - 1][0],
    )
    return options[default_choice - 1][1]()


def get_default_scalers():
    """Prompt for scalers and return the selected configuration.

    Returns a dictionary keyed by feature name. The ``rain`` entry contains
    a (transformation mode, scaler) tuple; all other entries are scalers.
    """
    return {
        "temp": _select_option(
            "temp",
            [
                (
                    "PowerTransformer (Yeo-Johnson)",
                    lambda: PowerTransformer(method="yeo-johnson"),
                ),
                ("MinMaxScaler", MinMaxScaler),
                (
                    "QuantileTransformer (uniform)",
                    lambda: QuantileTransformer(
                        output_distribution="uniform", random_state=42
                    ),
                ),
                (
                    "QuantileTransformer (normal)",
                    lambda: QuantileTransformer(
                        output_distribution="normal", random_state=42
                    ),
                ),
                ("RobustScaler", RobustScaler),
            ],
            "PowerTransformer (Yeo-Johnson)",
        ),
        "rh": _select_option(
            "rh",
            [
                (
                    "QuantileTransformer (uniform)",
                    lambda: QuantileTransformer(
                        output_distribution="uniform", random_state=42
                    ),
                ),
                ("MinMaxScaler", MinMaxScaler),
                (
                    "PowerTransformer (Yeo-Johnson)",
                    lambda: PowerTransformer(method="yeo-johnson"),
                ),
                (
                    "QuantileTransformer (normal)",
                    lambda: QuantileTransformer(
                        output_distribution="normal", random_state=42
                    ),
                ),
                ("RobustScaler", RobustScaler),
            ],
            "QuantileTransformer (uniform)",
        ),
        "prs": _select_option(
            "prs",
            [
                (
                    "QuantileTransformer (normal)",
                    lambda: QuantileTransformer(
                        output_distribution="normal", random_state=42
                    ),
                ),
                ("MinMaxScaler", MinMaxScaler),
                (
                    "PowerTransformer (Yeo-Johnson)",
                    lambda: PowerTransformer(method="yeo-johnson"),
                ),
                (
                    "QuantileTransformer (uniform)",
                    lambda: QuantileTransformer(
                        output_distribution="uniform", random_state=42
                    ),
                ),
                ("RobustScaler", RobustScaler),
            ],
            "QuantileTransformer (normal)",
        ),
        "rain": _select_option(
            "rain",
            [
                ("log1p + MinMaxScaler", lambda: ("log1p", MinMaxScaler())),
                (
                    "MinMaxScaler (no log transform)",
                    lambda: ("none", MinMaxScaler()),
                ),
                (
                    "PowerTransformer (Yeo-Johnson)",
                    lambda: (
                        "none",
                        PowerTransformer(method="yeo-johnson"),
                    ),
                ),
                (
                    "QuantileTransformer (uniform)",
                    lambda: (
                        "none",
                        QuantileTransformer(
                            output_distribution="uniform", random_state=42
                        ),
                    ),
                ),
                ("RobustScaler", lambda: ("none", RobustScaler())),
            ],
            "log1p + MinMaxScaler",
        ),
        "wind": _select_option(
            "wind",
            [
                ("RobustScaler", RobustScaler),
                ("MinMaxScaler", MinMaxScaler),
                (
                    "PowerTransformer (Yeo-Johnson)",
                    lambda: PowerTransformer(method="yeo-johnson"),
                ),
                (
                    "QuantileTransformer (uniform)",
                    lambda: QuantileTransformer(
                        output_distribution="uniform", random_state=42
                    ),
                ),
                (
                    "QuantileTransformer (normal)",
                    lambda: QuantileTransformer(
                        output_distribution="normal", random_state=42
                    ),
                ),
            ],
            "RobustScaler",
        ),
    }


def fit_and_transform_scalers(
    df,
    train_mask,
    test_mask,
    val_mask,
    config,
    temp_cols,
    rh_cols,
    prs_cols,
    rain_col,
    wind_cols,
    date_col="Date",
):
    train = df.loc[train_mask].copy()
    test = df.loc[test_mask].copy()
    val = df.loc[val_mask].copy()

    has_date = date_col in train.columns
    if has_date:
        train_dates = train[date_col].copy()
        test_dates = test[date_col].copy()
        val_dates = val[date_col].copy()
        train = train.drop(columns=[date_col])
        test = test.drop(columns=[date_col])
        val = val.drop(columns=[date_col])

    train = train.apply(pd.to_numeric, errors="coerce")
    test = test.apply(pd.to_numeric, errors="coerce")
    val = val.apply(pd.to_numeric, errors="coerce")

    train = train.dropna().reset_index(drop=True)
    test = test.dropna().reset_index(drop=True)
    val = val.dropna().reset_index(drop=True)

    temp_scaler = config["temp"]
    temp_scaler.fit(train[temp_cols])
    train[temp_cols] = temp_scaler.transform(train[temp_cols])
    test[temp_cols] = temp_scaler.transform(test[temp_cols])
    val[temp_cols] = temp_scaler.transform(val[temp_cols])

    rh_scaler = config["rh"]
    rh_scaler.fit(train[rh_cols])
    train[rh_cols] = rh_scaler.transform(train[rh_cols])
    test[rh_cols] = rh_scaler.transform(test[rh_cols])
    val[rh_cols] = rh_scaler.transform(val[rh_cols])

    prs_scaler = config["prs"]
    prs_scaler.fit(train[prs_cols])
    train[prs_cols] = prs_scaler.transform(train[prs_cols])
    test[prs_cols] = prs_scaler.transform(test[prs_cols])
    val[prs_cols] = prs_scaler.transform(val[prs_cols])

    mode, rain_scaler = config["rain"]
    if mode == "log1p":
        train_rain = np.log1p(train[[rain_col]])
        rain_scaler.fit(train_rain)
        train[[rain_col]] = rain_scaler.transform(train_rain)
        test[[rain_col]] = rain_scaler.transform(np.log1p(test[[rain_col]]))
        val[[rain_col]] = rain_scaler.transform(np.log1p(val[[rain_col]]))
    else:
        rain_scaler.fit(train[[rain_col]])
        train[[rain_col]] = rain_scaler.transform(train[[rain_col]])
        test[[rain_col]] = rain_scaler.transform(test[[rain_col]])
        val[[rain_col]] = rain_scaler.transform(val[[rain_col]])

    wind_scaler = config["wind"]
    wind_scaler.fit(train[wind_cols])
    train[wind_cols] = wind_scaler.transform(train[wind_cols])
    test[wind_cols] = wind_scaler.transform(test[wind_cols])
    val[wind_cols] = wind_scaler.transform(val[wind_cols])

    if has_date:
        train[date_col] = train_dates.iloc[:len(train)].values
        test[date_col] = test_dates.iloc[:len(test)].values
        val[date_col] = val_dates.iloc[:len(val)].values

    fitted_scalers = {
        "temp": temp_scaler,
        "rh": rh_scaler,
        "prs": prs_scaler,
        "rain": rain_scaler,
        "wind": wind_scaler,
        "rain_mode": mode,
    }
    return train, test, val, fitted_scalers

